import base64
import binascii
import json
import mimetypes
from pathlib import PurePath
from typing import Any

from starlette.datastructures import UploadFile
from starlette.requests import Request

from .config import Settings
from .errors import ContentAnalysisError, FileSizeLimitExceeded
from .models import Attachment, ExtractionResult, Segment
from .tika import TikaClient


_ARCHIVE_SUFFIXES = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"}
_ENCRYPTED_SUFFIXES = {".enc", ".encrypted", ".gpg", ".pgp", ".aes"}
_ARCHIVE_TYPES = {
    "application/zip",
    "application/x-tar",
    "application/gzip",
    "application/x-7z-compressed",
    "application/x-rar-compressed",
    "application/x-bzip2",
    "application/x-xz",
}
_RAW_TEXT_KEYS = {"content", "text", "input", "output", "arguments"}


def _pointer(path: str, key: Any) -> str:
    escaped = str(key).replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


class ContentExtractor:
    def __init__(self, settings: Settings, tika: TikaClient):
        self.settings = settings
        self.tika = tika

    async def extract(self, request: Request, raw_body: bytes) -> ExtractionResult:
        segments: list[Segment] = []
        attachments: list[Attachment] = []
        if request.url.query:
            segments.append(Segment(request.url.query, "query", ""))
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if not raw_body:
            return ExtractionResult(tuple(segments), ())
        if content_type == "application/json" or content_type.endswith("+json"):
            try:
                document = json.loads(raw_body)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ContentAnalysisError("Некорректный JSON-запрос") from exc
            await self._walk_json(document, segments, attachments, "")
        elif content_type == "multipart/form-data":
            await self._read_multipart(request, segments, attachments)
        elif content_type.startswith("text/"):
            segments.append(Segment(self._decode_text(raw_body), "request", ""))
        else:
            filename = PurePath(request.url.path).name or "request.bin"
            text = await self._document_text(filename, content_type, raw_body)
            attachments.append(Attachment(filename, content_type, raw_body))
            if text:
                segments.append(Segment(text, "attachment", filename))
        return ExtractionResult(tuple(segments), tuple(attachments))

    async def _walk_json(
        self,
        value: Any,
        segments: list[Segment],
        attachments: list[Attachment],
        path: str,
        key_name: str | None = None,
    ) -> None:
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            text = f"{key_name}: {value}" if key_name else str(value)
            segments.append(Segment(text, "request", path))
            return
        if isinstance(value, str):
            if key_name and key_name not in _RAW_TEXT_KEYS:
                value = f"{key_name}: {value}"
            segments.append(Segment(value, "request", path))
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                await self._walk_json(item, segments, attachments, _pointer(path, index))
            return
        if not isinstance(value, dict):
            raise ContentAnalysisError("Неподдерживаемое значение в JSON-запросе")
        block_type = str(value.get("type", "")).lower()
        if block_type in {"image", "image_url", "input_image", "audio", "input_audio"}:
            for key, item in value.items():
                if key not in {"data", "source", "file_data", "image_url"}:
                    await self._walk_json(item, segments, attachments, _pointer(path, key), key)
            return
        if isinstance(value.get("file"), dict) and value["file"].get("file_data"):
            file = value["file"]
            data = self._decode_base64(str(file["file_data"]))
            name = str(file.get("filename") or f"attachment-{len(attachments) + 1}.bin")
            content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
            text = await self._document_text(name, content_type, data)
            attachments.append(Attachment(name, content_type, data))
            if text:
                segments.append(Segment(text, "attachment", name))
        source = value.get("source")
        if block_type in {"document", "file", "input_file"} and isinstance(source, dict) and source.get("type") == "base64":
            data = self._decode_base64(str(source.get("data", "")))
            name = str(value.get("filename") or value.get("name") or f"attachment-{len(attachments) + 1}.bin")
            content_type = str(source.get("media_type") or mimetypes.guess_type(name)[0] or "application/octet-stream")
            text = await self._document_text(name, content_type, data)
            attachments.append(Attachment(name, content_type, data))
            if text:
                segments.append(Segment(text, "attachment", name))
        for key, item in value.items():
            item_path = _pointer(path, key)
            if key in {"file_data"} or (key == "source" and isinstance(item, dict) and item.get("type") == "base64"):
                continue
            if key == "file" and isinstance(item, dict) and item.get("file_data"):
                continue
            await self._walk_json(item, segments, attachments, item_path, key)

    async def _read_multipart(
        self,
        request: Request,
        segments: list[Segment],
        attachments: list[Attachment],
    ) -> None:
        try:
            form = await request.form(max_part_size=self.settings.file_size_limit)
        except Exception as exc:
            raise ContentAnalysisError("Некорректный multipart-запрос") from exc
        for key, value in form.multi_items():
            if isinstance(value, UploadFile):
                data = await value.read()
                name = value.filename or f"attachment-{len(attachments) + 1}.bin"
                content_type = value.content_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
                text = await self._document_text(name, content_type, data)
                attachments.append(Attachment(name, content_type, data))
                if text:
                    segments.append(Segment(text, "attachment", name))
            else:
                text = str(value)
                if key in {"metadata", "request", "document"}:
                    try:
                        await self._walk_json(json.loads(text), segments, attachments, f"/{key}")
                        continue
                    except json.JSONDecodeError:
                        pass
                segments.append(Segment(f"{key}: {text}", "request", f"/{key}"))

    async def _document_text(self, name: str, content_type: str, data: bytes) -> str | None:
        if len(data) > self.settings.file_size_limit:
            raise FileSizeLimitExceeded(f"Файл {name} превышает FILE_SIZE_LIMIT")
        suffix = PurePath(name).suffix.lower()
        content_type = content_type.split(";", 1)[0].lower()
        if suffix in _ARCHIVE_SUFFIXES or suffix in _ENCRYPTED_SUFFIXES or content_type in _ARCHIVE_TYPES:
            return None
        if suffix == ".pdf" and b"/Encrypt" in data:
            return None
        if content_type.startswith(("image/", "audio/")):
            return None
        if content_type.startswith("text/") or suffix in {".txt", ".md", ".csv", ".log", ".yaml", ".yml"}:
            return self._decode_text(data)
        return await self.tika.extract(data, content_type)

    @staticmethod
    def _decode_text(data: bytes) -> str:
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ContentAnalysisError("Текстовый файл должен использовать UTF-8") from exc

    @staticmethod
    def _decode_base64(value: str) -> bytes:
        try:
            if value.startswith("data:"):
                value = value.split(",", 1)[1]
            return base64.b64decode(value, validate=True)
        except (ValueError, IndexError, binascii.Error) as exc:
            raise ContentAnalysisError("Некорректные base64-данные вложения") from exc
