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
from .net import strict_json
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
_RAW_TEXT_KEYS = {"content", "text", "input", "output"}
_MEDIA_BLOCKS = {"image", "image_url", "input_image", "audio", "input_audio"}
_DOCUMENT_BLOCKS = {"document", "file", "input_file"}
_FILE_FIELDS = ("files", "attachments", "file", "document", "documents", "input_file")
_FILE_PAYLOAD_KEYS = {
    "file", "file_data", "file_url", "source", "content", "text", "data", "url",
    "image_url", "audio_url", "input_audio", "caption",
}
# A data URI can also occur in Markdown or serialized tool results.
_MEDIA_HEADER = re.compile(
    r"data:(?:image|audio)/[\w.+-]+(?:;[\w.+-]+=[\w.+-]+)*;base64,",
    re.IGNORECASE | re.ASCII,
)
_INLINE_MEDIA = re.compile(_MEDIA_HEADER.pattern + r"""([^\s"'<>)}\]\\,;&\x60]*)""", _MEDIA_HEADER.flags)


def _pointer(path: str, key: Any) -> str:
    escaped = str(key).replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


def _items(value: Any, path: str) -> Iterator[tuple[Any, str]]:
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield item, _pointer(path, index)
    elif value is not None:
        yield value, path


def _is_result(block: Any) -> bool:
    return isinstance(block, dict) and str(block.get("type", "")).endswith(("tool_result", "_call_output"))


def _is_user_turn(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    # Anthropic delivers tool results in a user envelope. A results-only turn
    # must not displace the user's actual question.
    return any(not _is_result(part) for part, _ in _items(message.get("content"), ""))


def _message_parts(value: Any, path: str, *, is_input: bool) -> Iterator[tuple[Any, str, str]]:
    """Select payloads in wire order, keeping the original JSON pointers."""
    messages = value if isinstance(value, list) else [value]
    last_user = next((msg for msg in reversed(messages) if _is_user_turn(msg)), None)
    for message, pointer in _items(value, path):
        if isinstance(message, str) and is_input:
            yield message, pointer, "text"
            continue
        if not isinstance(message, dict):
            raise ContentAnalysisError("Некорректный формат сообщения")
        role = message.get("role")
        if role in ("system", "developer"):
            continue
        if _is_result(message):
            yield from _result_parts(message, pointer)
            continue
        if is_input and role is None and message.get("type") == "mcp_call":
            yield message.get("output"), _pointer(pointer, "output"), "result"
            continue
        if role in ("tool", "function"):
            yield message.get("content"), _pointer(pointer, "content"), "result"
        elif role == "user":
            for part, location in _items(message.get("content"), _pointer(pointer, "content")):
                yield from _content_part(part, location, include_text=message is last_user)
        elif role == "assistant":
            # Server-side tools may return result blocks alongside assistant text.
            for part, location in _items(message.get("content"), _pointer(pointer, "content")):
                if _is_result(part):
                    yield from _result_parts(part, location)
            continue
        elif is_input and role is None:
            # Responses API accepts standalone input_text and input_file blocks.
            yield from _content_part(message, pointer, include_text=True)
            continue
        else:
            continue
        for key in _FILE_FIELDS:
            if key in message:
                yield message[key], _pointer(pointer, key), "attachment"


def _result_parts(block: dict, path: str) -> Iterator[tuple[Any, str, str]]:
    key = "output" if block["type"].endswith("_call_output") else "content"
    yield block.get(key), _pointer(path, key), "result"


def _content_part(part: Any, path: str, *, include_text: bool) -> Iterator[tuple[Any, str, str]]:
    if isinstance(part, str):
        if include_text:
            yield part, path, "text"
        return
    if not isinstance(part, dict):
        raise ContentAnalysisError("Некорректный блок содержимого сообщения")
    kind = str(part.get("type") or "")
    if _is_result(part):
        yield from _result_parts(part, path)
    elif kind in _DOCUMENT_BLOCKS or kind in _MEDIA_BLOCKS or "file_data" in part:
        yield part, path, "attachment"
    elif include_text and kind in ("", "text", "input_text"):
        if "text" in part:
            yield part["text"], _pointer(path, "text"), "text"
        elif "data" in part and "content_type" in part:
            yield part, path, "attachment"


def _payloads(document: Any, path: str) -> Iterator[tuple[Any, str, str]]:
    if not isinstance(document, dict):
        raise ContentAnalysisError("Ожидался JSON-объект запроса")
    # Use the conversation when present. Input and prompt are alternatives for
    # APIs without a messages array, not additional user messages.
    conversation = next((name for name in ("messages", "input", "prompt") if name in document), None)
    for key, value in document.items():
        pointer = _pointer(path, key)
        if key in _FILE_FIELDS:
            yield value, pointer, "attachment"
        elif key != conversation:
            continue
        elif key == "prompt":
            for prompt, location in _items(value, pointer):
                if isinstance(prompt, str):
                    yield prompt, location, "text"
        else:
            yield from _message_parts(value, pointer, is_input=key == "input")


class ContentExtractor:
    def __init__(self, settings: Settings, tika: TikaClient):
        self.settings = settings
        self.tika = tika

    async def extract(self, request: Request, raw_body: bytes) -> tuple[Segment, ...]:
        segments: list[Segment] = []
        file_numbers = count(1)
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if not raw_body:
            return tuple(segments)
        if content_type == "application/json" or content_type.endswith("+json"):
            try:
                document = strict_json(raw_body)
            except (ValueError, RecursionError) as exc:
                raise ContentAnalysisError("Некорректный JSON-запрос") from exc
            await self._read_json(document, segments, file_numbers)
        elif content_type == "multipart/form-data":
            try:
                await self._read_multipart(request, segments, file_numbers)
            finally:
                # The proxy uses raw_body. Release spooled uploads before waiting on either model.
                await request.close()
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
                yield Segment(segment.text[start:match.start()], segment.source, segment.path, segment.offset + start)
            start = match.end()
        if not start:
            yield segment
        elif start < len(segment.text):
            yield Segment(segment.text[start:], segment.source, segment.path, segment.offset + start)

    async def _read_json(
        self, document: Any, segments: list[Segment], file_numbers: Iterator[int], path: str = "",
    ) -> None:
        for value, pointer, kind in _payloads(document, path):
            await self._read_payload(value, segments, file_numbers, pointer, kind)

    async def _read_payload(
        self, value: Any, segments: list[Segment], file_numbers: Iterator[int], path: str,
        kind: str, key_name: str | None = None,
    ) -> None:
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, (str, int, float)):
            text = str(value)
            prefix = ""
            if key_name and key_name not in _RAW_TEXT_KEYS and not _MEDIA_HEADER.match(text):
                prefix = f"{key_name}: "
            source = {"result": "tool_result", "attachment": "attachment"}.get(kind, "request")
            segments.append(Segment(prefix + text, source, path, -len(prefix)))
            return
        if isinstance(value, list):
            for item, location in _items(value, path):
                await self._read_payload(item, segments, file_numbers, location, kind)
            return
        if not isinstance(value, dict) or kind == "text":
            raise ContentAnalysisError("Неподдерживаемое содержимое сообщения")
        block_type = str(value.get("type", "")).lower()
        media_type = str(
            value.get("media_type") or value.get("content_type") or value.get("mime_type") or ""
        ).lower()
        is_media = (
            block_type in _MEDIA_BLOCKS or key_name == "input_audio"
            or media_type.startswith(("image/", "audio/"))
        )
        attachment = kind == "attachment" or block_type in _DOCUMENT_BLOCKS or is_media
        for key, item in value.items():
            if item is None:
                continue
            if attachment and key not in _FILE_PAYLOAD_KEYS:
                continue
            if block_type in {"text", "input_text", "output_text"} and "text" in value and key != "text":
                continue
            item_path = _pointer(path, key)
            if is_media and key in {"data", "file_data"} and isinstance(item, str):
                if not re.match(r"https?://", item, re.IGNORECASE):
                    self._decode_base64(item)
                    continue
            if attachment and not is_media and (key == "file_data" or (key == "data" and block_type == "base64")):
                await self._embedded_file(item, value, media_type, segments, file_numbers)
                continue
            if key == "source" and isinstance(item, dict) and item.get("type") == "base64" and attachment:
                source_type = str(item.get("media_type") or media_type).lower()
                if is_media or source_type.startswith(("image/", "audio/")):
                    self._decode_base64(item.get("data"))
                else:
                    await self._embedded_file(item.get("data"), value, source_type, segments, file_numbers)
                continue
            await self._read_payload(
                item, segments, file_numbers, item_path, "attachment" if attachment else kind, key,
            )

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
            elif key in ("request", "messages", "input", "prompt", *_FILE_FIELDS):
                text = str(value)
                if key in {"request", "messages"} or (key == "input" and text.lstrip().startswith(("[", "{"))):
                    try:
                        parsed = strict_json(text)
                    except json.JSONDecodeError as exc:
                        if key == "input":
                            segments.append(Segment(text, "request", "/input"))
                            continue
                        raise ContentAnalysisError("Некорректный JSON в multipart-запросе") from exc
                    if key == "request":
                        await self._read_json(parsed, segments, file_numbers, "/request")
                    else:
                        await self._read_json({key: parsed}, segments, file_numbers)
                elif key in _FILE_FIELDS:
                    try:
                        attachment = strict_json(text)
                    except json.JSONDecodeError:
                        attachment = text
                    await self._read_payload(attachment, segments, file_numbers, _pointer("", key), "attachment")
                else:
                    segments.append(Segment(text, "request", _pointer("", key)))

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
