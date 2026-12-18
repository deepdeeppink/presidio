import logging
import uuid
from typing import Any

from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .config import Settings
from .content import ContentExtractor
from .errors import (
    AnalyzerUnavailable,
    GuardrailsError,
    SensitiveDataDetected,
)
from .metrics import REQUESTS
from .presidio import Cascade, EntityCatalog, PresidioClient
from .proxy import LLMProxy
from .tika import TikaClient


logger = logging.getLogger("guardrails")


def _protocol(request: Request) -> str:
    if request.url.path.endswith("/v1/messages") or "anthropic-version" in request.headers:
        return "anthropic"
    return "openai"


def _error_response(
    request: Request,
    error: GuardrailsError,
    request_id: str,
) -> JSONResponse:
    if _protocol(request) == "anthropic":
        document: dict[str, Any] = {
            "type": "error",
            "error": {
                "type": "invalid_request_error" if error.status_code < 500 else "api_error",
                "message": error.message,
            },
            "request_id": request_id,
        }
    else:
        document = {"error": {"message": error.message, "type": error.error_type, "code": error.error_type}}
    if isinstance(error, SensitiveDataDetected):
        document["error"].update(error.details)
    return JSONResponse(document, status_code=error.status_code)


def create_app() -> FastAPI:
    settings = Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    catalog = EntityCatalog(settings.entities_path)
    extractor = ContentExtractor(settings, TikaClient(settings))
    cascade = Cascade(settings, PresidioClient(settings, catalog))
    proxy = LLMProxy(settings)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.extractor = extractor
    app.state.cascade = cascade
    app.state.proxy = proxy

    @app.get("/health/live")
    async def live() -> dict[str, bool]:
        return {"alive": True}

    @app.get("/health/ready")
    async def ready() -> dict[str, bool]:
        return {"ready": True}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
    async def gateway(request: Request, path: str = "") -> Response:
        request_id = request.headers.get(settings.request_id_header) or uuid.uuid4().hex
        try:
            raw_body = await request.body()
            segments = await extractor.extract(request, raw_body)
            decision = await cascade.analyze(segments)
            if not decision.allowed:
                error = SensitiveDataDetected(decision, settings.level_up, settings.error_findings_limit)
                REQUESTS.labels(outcome="blocked").inc()
                return _error_response(request, error, request_id)
            response = await proxy.forward(request, raw_body)
            REQUESTS.labels(outcome="allowed").inc()
            return response
        except GuardrailsError as exc:
            logger.warning("Запрос %s отклонён: %s", request_id, exc.error_type)
            REQUESTS.labels(outcome=exc.error_type).inc()
            return _error_response(request, exc, request_id)
        except Exception:
            logger.exception("Внутренняя ошибка обработки запроса %s", request_id)
            error = AnalyzerUnavailable("Внутренняя ошибка проверки запроса")
            REQUESTS.labels(outcome="internal_error").inc()
            return _error_response(request, error, request_id)

    return app


app = create_app()
