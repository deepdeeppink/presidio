import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from starlette.requests import Request

from .config import Settings
from .errors import AuditUnavailable
from .models import Attachment, Decision


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SENSITIVE_HEADERS = {"authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key"}


def _component(value: str) -> str:
    if _SAFE_COMPONENT.fullmatch(value):
        return value
    return hashlib.sha256(value.encode()).hexdigest()


class S3Audit:
    def __init__(self, settings: Settings):
        self.settings = settings
        verify: str | bool = settings.ca_bundle_path if settings.s3_use_ssl else False
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
            use_ssl=settings.s3_use_ssl,
            verify=verify,
            config=BotoConfig(
                connect_timeout=settings.s3_timeout,
                read_timeout=settings.s3_timeout,
                retries={"max_attempts": 2},
                s3={"addressing_style": "path"},
            ),
        )

    def _key(self, session_id: str, request_id: str, suffix: str) -> str:
        parts = [self.settings.s3_prefix, _component(session_id), _component(request_id), suffix]
        return "/".join(part for part in parts if part)

    async def _put(self, key: str, body: bytes, content_type: str) -> None:
        try:
            await asyncio.to_thread(
                self.client.put_object,
                Bucket=self.settings.s3_bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
            )
        except (BotoCoreError, ClientError, OSError) as exc:
            raise AuditUnavailable("Не удалось сохранить обязательный аудит в S3") from exc

    async def write_initial(self, session_id: str, request_id: str, request: Request, raw_body: bytes) -> None:
        headers = {key: value for key, value in request.headers.items() if key.lower() not in _SENSITIVE_HEADERS}
        metadata = {
            "request_id": request_id,
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": request.method,
            "path": request.url.path,
            "query": request.url.query,
            "headers": headers,
            "body_size": len(raw_body),
        }
        await self._put(self._key(session_id, request_id, "request.bin"), raw_body, "application/octet-stream")
        await self._put(
            self._key(session_id, request_id, "metadata.json"),
            json.dumps(metadata, ensure_ascii=False).encode(),
            "application/json",
        )

    async def write_attachments(self, session_id: str, request_id: str, attachments: tuple[Attachment, ...]) -> None:
        for index, attachment in enumerate(attachments, start=1):
            safe_name = _component(attachment.name)
            await self._put(
                self._key(session_id, request_id, f"attachments/{index:03d}-{safe_name}"),
                attachment.data,
                attachment.content_type or "application/octet-stream",
            )

    async def write_decision(
        self,
        session_id: str,
        request_id: str,
        decision: Decision | None,
        entities_digest: str,
        error: dict[str, Any] | None = None,
    ) -> None:
        document: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "entities_sha256": entities_digest,
            "decision": decision.as_dict() if decision else None,
            "error": error,
        }
        await self._put(
            self._key(session_id, request_id, "decision.json"),
            json.dumps(document, ensure_ascii=False).encode(),
            "application/json",
        )
