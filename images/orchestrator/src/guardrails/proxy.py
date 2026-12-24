import logging
from contextlib import AsyncExitStack
from time import perf_counter

import httpx
from starlette.requests import Request
from starlette.responses import StreamingResponse

from .config import Settings
from .errors import UpstreamTimeout, UpstreamUnavailable
from .metrics import UPSTREAM_DURATION
from .net import api_url


_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_SKIPPED_REQUEST = _HOP_BY_HOP | {"host", "content-length", "authorization", "x-api-key"}
_GENERATION_PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")
logger = logging.getLogger(__name__)


class LLMProxy:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def forward(self, request: Request, raw_body: bytes, *, request_id: str) -> StreamingResponse:
        url = api_url(self.settings.target_llm_url, request.url.path)
        query = request.scope.get("query_string", b"")
        if query:
            url += "?" + query.decode("latin-1")
        skipped = _SKIPPED_REQUEST | {self.settings.session_header.lower()}
        if self.settings.analysis_mode == "combo":
            skipped.update({"x-model-provider", "x-bf-vk"})
        headers = [(key, value) for key, value in request.headers.items() if key.lower() not in skipped]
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
            key: value for key, value in response.headers.items() if key.lower() not in _HOP_BY_HOP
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
