import asyncio
import logging
import re
import uuid
from contextlib import asynccontextmanager
from time import perf_counter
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
    PolicyViolation,
    SensitiveDataDetected,
    UpstreamTimeout,
)
from .metrics import REQUESTS
from .presidio import Cascade, EntityCatalog, PresidioClient
from .proxy import LLMProxy
from .tika import TikaClient


logger = logging.getLogger("guardrails")
CHECK_FAILED = "Запрос не отправлен. Не удалось завершить проверку данных. Повторите попытку позже."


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
    if isinstance(error, (PolicyViolation, SensitiveDataDetected)):
        document["error"].update(error.details)
    return JSONResponse(document, status_code=error.status_code)


def create_app() -> FastAPI:
    settings = Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    combo = settings.analysis_mode == "combo"
    if combo:
        # Default access/debug records may contain URLs, headers and multipart data.
        for name in ("httpx", "httpcore", "python_multipart", "multipart"):
            logging.getLogger(name).setLevel(logging.ERROR)
    catalog = EntityCatalog(settings.entities_path, combo=combo)
    extractor = ContentExtractor(settings, TikaClient(settings))
    presidio = PresidioClient(settings, catalog)
    cascade = Cascade(settings, presidio)
    proxy = LLMProxy(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await cascade.aclose()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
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
        request_id = request.headers.get(settings.request_id_header, "")
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", request_id):
            request_id = uuid.uuid4().hex
        started = perf_counter()
        stage = "request"
        version = catalog.policy.version if catalog.policy else "langextract"
        try:
            raw_body = await request.body()
            async with asyncio.timeout(settings.response_start_timeout):
                stage = "extract"
                logger.info("request_id=%s stage=extract", request_id)
                segments = await extractor.extract(request, raw_body)
                stage = "presidio"
                decision = await cascade.analyze(segments, request_id=request_id)
                if catalog.policy:
                    logger.info(
                        "request_id=%s stage=decision layer=%s rules=%s status=%s elapsed=%.3fs codes=%s",
                        request_id, decision.final_layer, version, "allowed" if decision.allowed else "blocked",
                        perf_counter() - started, ",".join(decision.codes) or "-",
                    )
                if not decision.allowed:
                    if catalog.policy:
                        error = PolicyViolation(decision.codes, catalog.policy.reasons)
                    else:
                        error = SensitiveDataDetected(decision, settings.level_up, settings.error_findings_limit)
                    REQUESTS.labels(outcome="blocked").inc()
                    return _error_response(request, error, request_id)
                stage = "target_llm"
                logger.info("request_id=%s stage=target_llm elapsed=%.3fs", request_id, perf_counter() - started)
                response = await proxy.forward(request, raw_body, request_id=request_id)
            REQUESTS.labels(outcome="allowed").inc()
            return response
        except (GuardrailsError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError):
                error = UpstreamTimeout() if stage == "target_llm" else AnalyzerUnavailable(
                    "Истекло время проверки запроса"
                )
            else:
                error = exc
            logger.warning(
                "request_id=%s stage=%s elapsed=%.3fs error=%s status=%d rules=%s codes=-",
                request_id, stage, perf_counter() - started, error.error_type, error.status_code, version,
            )
            REQUESTS.labels(outcome=error.error_type).inc()
            if combo and stage != "target_llm":
                error.message = CHECK_FAILED
            return _error_response(request, error, request_id)
        except Exception as exc:
            logger.error(
                "request_id=%s stage=%s elapsed=%.3fs error=%s status=503 rules=%s codes=-",
                request_id, stage, perf_counter() - started, type(exc).__name__, version,
            )
            error = AnalyzerUnavailable(CHECK_FAILED)
            REQUESTS.labels(outcome="internal_error").inc()
            return _error_response(request, error, request_id)

    return app


app = create_app()
