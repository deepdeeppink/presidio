from time import perf_counter

import httpx
from starlette.requests import Request
from starlette.responses import StreamingResponse

from .config import Settings
from .errors import UpstreamUnavailable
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


class LLMProxy:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def forward(self, request: Request, raw_body: bytes) -> StreamingResponse:
        url = api_url(self.settings.target_llm_url, request.url.path)
        query = request.scope.get("query_string", b"")
        if query:
            url += "?" + query.decode("latin-1")
        skipped = _SKIPPED_REQUEST | {self.settings.session_header.lower()}
        headers = [(key, value) for key, value in request.headers.items() if key.lower() not in skipped]
        headers.append(("authorization", f"Bearer {self.settings.target_llm_key}"))
        try:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(None, connect=self.settings.target_connect_timeout),
                verify=self.settings.ssl_context(url, self.settings.target_tls_verify),
                trust_env=False,
            )
            upstream_request = client.build_request(request.method, url, headers=headers, content=raw_body)
            started = perf_counter()
            try:
                response = await client.send(upstream_request, stream=True)
            except Exception:
                await client.aclose()
                raise
            UPSTREAM_DURATION.observe(perf_counter() - started)
        except (httpx.HTTPError, OSError) as exc:
            raise UpstreamUnavailable() from exc
        response_headers = {
            key: value for key, value in response.headers.items() if key.lower() not in _HOP_BY_HOP
        }

        async def stream():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()
                await client.aclose()

        return StreamingResponse(stream(), status_code=response.status_code, headers=response_headers)
