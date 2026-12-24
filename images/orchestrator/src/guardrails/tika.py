import httpx

from .config import Settings
from .errors import AnalyzerUnavailable, ContentAnalysisError


class TikaClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def extract(self, data: bytes, content_type: str) -> str | None:
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.tika_timeout,
                verify=self.settings.ssl_context(self.settings.tika_url, self.settings.tika_tls_verify),
                trust_env=False,
            ) as client:
                response = await client.put(
                    f"{self.settings.tika_url}/tika",
                    content=data,
                    headers={
                        "Content-Type": content_type or "application/octet-stream",
                        "Accept": "text/plain; charset=UTF-8",
                    },
                )
        except (httpx.HTTPError, OSError) as exc:
            raise AnalyzerUnavailable("Apache Tika недоступен") from exc
        if response.status_code != 200:
            if response.status_code >= 400 and "encrypt" in response.text.lower():
                return None
            raise ContentAnalysisError("Apache Tika не смог извлечь текст документа")
        return response.text
