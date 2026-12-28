import json
import logging
from contextlib import AsyncExitStack
from time import perf_counter

import httpx
from starlette.requests import Request
from starlette.responses import StreamingResponse

from .config import Settings
from .errors import ContentAnalysisError, UpstreamTimeout, UpstreamUnavailable
from .metrics import UPSTREAM_DURATION
from .net import HOP_BY_HOP, SKIPPED_REQUEST, api_url, strict_json


_GENERATION_PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")
logger = logging.getLogger(__name__)


def _with_defaults(request: Request, body: bytes, defaults: dict) -> bytes:
    if not defaults or request.method != "POST" or not request.url.path.rstrip("/").endswith(_GENERATION_PATHS):
        return body
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json" and not media_type.endswith("+json"):
        return body
    # The extractor already validated non-empty JSON. Preserve the client's exact
    # encoding (including numeric precision) by inserting only missing members.
    payload = strict_json(body) if body else None
    if not isinstance(payload, dict):
        raise ContentAnalysisError("Для параметров генерации требуется JSON-объект")
    missing = {key: value for key, value in defaults.items() if key not in payload}
    if not missing:
        return body
    members = json.dumps(missing, separators=(",", ":"), allow_nan=False).encode("ascii")[1:-1]
    end = body.rindex(b"}")
    return body[:end] + (b"," if payload else b"") + members + body[end:]


class LLMProxy:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def forward(self, request: Request, raw_body: bytes, *, request_id: str) -> StreamingResponse:
        raw_body = _with_defaults(request, raw_body, self.settings.target_llm_extra_params)
        url = api_url(self.settings.target_llm_url, request.url.path)
        query = request.scope.get("query_string", b"")
        if query:
            url += "?" + query.decode("latin-1")
        overrides = self.settings.target_llm_headers
        skipped = SKIPPED_REQUEST | {self.settings.session_header.lower()} | overrides.keys()
        headers = [(key, value) for key, value in request.headers.items() if key.lower() not in skipped]
        headers.extend(overrides.items())
        # We relay raw bytes. Do not advertise HTTPX's decoders on the caller's behalf.
        if "accept-encoding" not in request.headers:
            headers.append(("accept-encoding", "identity"))
        headers.append(("authorization", f"Bearer {self.settings.target_llm_key}"))
        started = perf_counter()
        try:
            async with AsyncExitStack() as stack:
                client = await stack.enter_async_context(httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        self.settings.target_read_timeout, connect=self.settings.target_connect_timeout,
                    ),
                    verify=self.settings.ssl_context(url, self.settings.target_tls_verify),
                    trust_env=False,
                ))
                response = await stack.enter_async_context(
                    client.stream(request.method, url, headers=headers, content=raw_body)
                )
                elapsed = perf_counter() - started
                UPSTREAM_DURATION.observe(elapsed)
                encoding = response.headers.get("content-encoding", "identity").lower()
                sse = response.headers.get("content-type", "").partition(";")[0].strip().lower() == "text/event-stream"
                logger.info(
                    "request_id=%s stage=target_headers status=%d elapsed=%.3fs encoding=%s sse=%s",
                    request_id, response.status_code, elapsed,
                    encoding if encoding in {"identity", "gzip", "deflate", "br", "zstd"} else "other", sse,
                )
                # Resolve an early disconnect or a stalled first byte before committing HTTP status.
                chunks = response.aiter_raw()
                first = await anext(chunks, b"")
                if sse and first:
                    logger.info(
                        "request_id=%s stage=target_body first bytes=%d elapsed=%.3fs",
                        request_id, len(first), perf_counter() - started,
                    )
                if not first and request.method == "POST" and request.url.path.endswith(_GENERATION_PATHS):
                    logger.warning("request_id=%s stage=target_body status=%d bytes=0", request_id, response.status_code)
                    if response.status_code == 200:
                        raise UpstreamUnavailable("Внешняя LLM вернула пустой ответ")
                resources = stack.pop_all()
        except (httpx.HTTPError, OSError) as exc:
            logger.warning(
                "request_id=%s stage=target_llm error=%s elapsed=%.3fs",
                request_id, type(exc).__name__, perf_counter() - started,
            )
            if isinstance(exc, httpx.TimeoutException):
                raise UpstreamTimeout() from exc
            raise UpstreamUnavailable() from exc
        response_headers = {
            key: value for key, value in response.headers.items() if key.lower() not in HOP_BY_HOP
        }

        async def stream():
            async with resources:
                size = len(first)
                if first:
                    yield first
                try:
                    async for chunk in chunks:
                        size += len(chunk)
                        yield chunk
                except (httpx.HTTPError, OSError) as exc:
                    logger.warning(
                        "request_id=%s stage=target_body error=%s bytes=%d elapsed=%.3fs",
                        request_id, type(exc).__name__, size, perf_counter() - started,
                    )
                    raise
                logger.info(
                    "request_id=%s stage=target_body done bytes=%d elapsed=%.3fs",
                    request_id, size, perf_counter() - started,
                )

        return StreamingResponse(stream(), status_code=response.status_code, headers=response_headers)
