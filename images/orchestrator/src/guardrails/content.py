import base64
import binascii
import json
import mimetypes
import re
from collections.abc import Iterator
from itertools import count
from pathlib import PurePath
from typing import Any

from starlette.datastructures import UploadFile
from starlette.requests import Request

from .config import Settings
from .errors import ContentAnalysisError, FileSizeLimitExceeded
from .models import Segment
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
_MEDIA_BLOCKS = {"image", "image_url", "input_image", "audio", "input_audio"}
_DOCUMENT_BLOCKS = {"document", "file", "input_file"}
_MESSAGE_PATH = re.compile(r"/(?:messages|input)/[0-9]+")
# A data URI can also occur in Markdown, serialized tool arguments or file metadata.
_MEDIA_HEADER = re.compile(
    r"data:(?:image|audio)/[\w.+-]+(?:;[\w.+-]+=[\w.+-]+)*;base64,",
    re.IGNORECASE | re.ASCII,
)
_INLINE_MEDIA = re.compile(_MEDIA_HEADER.pattern + r"""([^\s"'<>)}\]\\,;&\x60]*)""", _MEDIA_HEADER.flags)


def _pointer(path: str, key: Any) -> str:
    escaped = str(key).replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


class ContentExtractor:
    def __init__(self, settings: Settings, tika: TikaClient):
        self.settings = settings
        self.tika = tika

    async def extract(self, request: Request, raw_body: bytes) -> tuple[Segment, ...]:
        segments: list[Segment] = []
        file_numbers = count(1)
        if request.url.query:
            segments.append(Segment(request.url.query, "query", ""))
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if not raw_body:
            return tuple(segments)
        if content_type == "application/json" or content_type.endswith("+json"):
            try:
                document = json.loads(raw_body)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ContentAnalysisError("Некорректный JSON-запрос") from exc
            await self._walk_json(document, segments, file_numbers, "")
        elif content_type == "multipart/form-data":
            await self._read_multipart(request, segments, file_numbers)
        elif content_type.startswith("text/"):
            segments.append(Segment(self._decode_text(raw_body), "request", ""))
        else:
            filename = PurePath(request.url.path).name or "request.bin"
            text = await self._document_text(filename, content_type, raw_body)
            if text:
                segments.append(Segment(text, "attachment", filename))
        return tuple(part for segment in segments for part in self._split_media(segment))

    def _split_media(self, segment: Segment) -> Iterator[Segment]:
        start = 0
        for match in _INLINE_MEDIA.finditer(segment.text):
            self._decode_base64(match[1])
            if start < match.start():
                yield Segment(segment.text[start:match.start()], segment.source, segment.path, start)
            start = match.end()
        if not start:
            yield segment
        elif start < len(segment.text):
            yield Segment(segment.text[start:], segment.source, segment.path, start)

    async def _walk_json(
        self,
        value: Any,
        segments: list[Segment],
        file_numbers: Iterator[int],
        path: str,
        key_name: str | None = None,
        request_root: str = "",
    ) -> None:
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            text = f"{key_name}: {value}" if key_name else str(value)
            segments.append(Segment(text, "request", path))
            return
        if isinstance(value, str):
            if key_name and key_name not in _RAW_TEXT_KEYS and not _MEDIA_HEADER.match(value):
                value = f"{key_name}: {value}"
            segments.append(Segment(value, "request", path))
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                await self._walk_json(item, segments, file_numbers, _pointer(path, index), request_root=request_root)
            return
        if not isinstance(value, dict):
            raise ContentAnalysisError("Неподдерживаемое значение в JSON-запросе")
        block_type = str(value.get("type", "")).lower()
        media_type = str(
            value.get("media_type") or value.get("content_type") or value.get("mime_type") or ""
        ).lower()
        is_media = (
            block_type in _MEDIA_BLOCKS or key_name == "input_audio"
            or media_type.startswith(("image/", "audio/"))
        )
        message = block_type in {"", "message"} and _MESSAGE_PATH.fullmatch(path, len(request_root))
        for key, item in value.items():
            if item is None:
                continue
            # Only skip routing metadata. Tool schemas, arguments and results can
            # contain user data under the very same keys.
            if isinstance(item, str):
                if key == "model" and path == request_root:
                    continue
                if key == "role" and message:
                    continue
            item_path = _pointer(path, key)
            if (
                is_media and key in {"data", "file_data"} and isinstance(item, str)
                and not re.match(r"https?://", item, re.IGNORECASE)
            ):
                self._decode_base64(item)
                continue
            if not is_media and key == "file_data" and (key_name == "file" or block_type in _DOCUMENT_BLOCKS):
                await self._embedded_file(item, value, media_type, segments, file_numbers)
                continue
            if key == "source" and isinstance(item, dict) and item.get("type") == "base64":
                if is_media:
                    self._decode_base64(item.get("data"))
                elif block_type in _DOCUMENT_BLOCKS:
                    await self._embedded_file(item.get("data"), value, item.get("media_type"), segments, file_numbers)
                if is_media or block_type in _DOCUMENT_BLOCKS:
                    item = {k: v for k, v in item.items() if k != "data"}
            await self._walk_json(item, segments, file_numbers, item_path, key, request_root)

    async def _embedded_file(
        self, encoded: str, file: dict, media_type: str | None,
        segments: list[Segment], file_numbers: Iterator[int],
    ) -> None:
        data, embedded_type = self._decode_base64(encoded)
        number = next(file_numbers)
        name = str(file.get("filename") or file.get("name") or f"attachment-{number}.bin")
        content_type = embedded_type or media_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
        text = await self._document_text(name, content_type, data)
        if text:
            segments.append(Segment(text, "attachment", name))

    async def _read_multipart(
        self,
        request: Request,
        segments: list[Segment],
        file_numbers: Iterator[int],
    ) -> None:
        try:
            form = await request.form(max_part_size=self.settings.file_size_limit)
        except Exception as exc:
            raise ContentAnalysisError("Некорректный multipart-запрос") from exc
        for key, value in form.multi_items():
            if isinstance(value, UploadFile):
                data = await value.read()
                number = next(file_numbers)
                name = value.filename or f"attachment-{number}.bin"
                content_type = value.content_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
                text = await self._document_text(name, content_type, data)
                if text:
                    segments.append(Segment(text, "attachment", name))
            else:
                if key == "model":
                    continue
                text = str(value)
                if key in {"metadata", "request", "document"}:
                    try:
                        await self._walk_json(
                            json.loads(text), segments, file_numbers, f"/{key}",
                            request_root="/request" if key == "request" else "",
                        )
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

    def _decode_base64(self, value: str) -> tuple[bytes, str | None]:
        if not isinstance(value, str):
            raise ContentAnalysisError("Ожидалась строка base64 во вложении")
        media_type = None
        if value[:5].lower() == "data:":
            header, _, value = value.partition(",")
            if not header.lower().endswith(";base64"):
                raise ContentAnalysisError("Ожидалось вложение в формате base64")
            media_type = header[5:].split(";", 1)[0]
        if not value:
            raise ContentAnalysisError("Пустые base64-данные вложения")
        limit = self.settings.file_size_limit
        if len(value) > 4 * ((limit + 2) // 3):
            raise FileSizeLimitExceeded("Вложение превышает FILE_SIZE_LIMIT")
        try:
            data = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ContentAnalysisError("Некорректные base64-данные вложения") from exc
        if len(data) > limit:
            raise FileSizeLimitExceeded("Вложение превышает FILE_SIZE_LIMIT")
        return data, media_type
