import logging
import uuid
from typing import Any

from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .audit import S3Audit
from .config import Settings
from .content import ContentExtractor
from .errors import (
    AnalyzerUnavailable,
    AuditUnavailable,
    GuardrailsError,
    SensitiveDataDetected,
)
from .metrics import REQUESTS
from .models import Decision
from .presidio import Cascade, EntityCatalog, PresidioClient
from .proxy import LLMProxy
from .tika import TikaClient


logger = logging.getLogger("guardrails")


def _protocol(request: Request) -> str:
    if request.url.path.endswith("/v1/messages") or "anthropic-version" in request.headers:
        return "anthropic"
    return "openai"


def _public_findings(decision: Decision, limit: int) -> list[dict[str, Any]]:
    findings = []
    for analysis, finding in decision.findings[:limit]:
        item = finding.as_dict()
        item["source"] = analysis.segment.source
        item["path"] = analysis.segment.path
        findings.append(item)
    return findings


def _error_response(
    request: Request,
    error: GuardrailsError,
    request_id: str,
    findings_limit: int,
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
        total = len(error.decision.findings)
        payload = {
            "findings": _public_findings(error.decision, findings_limit),
            "findings_total": total,
            "findings_truncated": total > findings_limit,
        }
        document["error"].update(payload)
    return JSONResponse(document, status_code=error.status_code)


def create_app() -> FastAPI:
    settings = Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    catalog = EntityCatalog(settings.entities_path)
    audit = S3Audit(settings)
    extractor = ContentExtractor(settings, TikaClient(settings))
    cascade = Cascade(settings, PresidioClient(settings, catalog))
    proxy = LLMProxy(settings)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.audit = audit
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
        session_id = request.headers.get(settings.session_header) or request_id
        try:
            raw_body = await request.body()
            await audit.write_initial(session_id, request_id, request, raw_body)
            extracted = await extractor.extract(request, raw_body)
            await audit.write_attachments(session_id, request_id, extracted.attachments)
            decision = await cascade.analyze(extracted.segments)
            if not decision.allowed:
                raise SensitiveDataDetected(decision)
            await audit.write_decision(session_id, request_id, decision, catalog.digest)
            response = await proxy.forward(request, raw_body)
            REQUESTS.labels(outcome="allowed").inc()
            return response
        except SensitiveDataDetected as exc:
            await audit.write_decision(session_id, request_id, exc.decision, catalog.digest)
            REQUESTS.labels(outcome="blocked").inc()
            return _error_response(request, exc, request_id, settings.error_findings_limit)
        except GuardrailsError as exc:
            logger.warning("Запрос %s отклонён: %s", request_id, exc.error_type)
            try:
                await audit.write_decision(
                    session_id,
                    request_id,
                    None,
                    catalog.digest,
                    {"type": exc.error_type, "message": exc.message},
                )
            except AuditUnavailable:
                pass
            REQUESTS.labels(outcome=exc.error_type).inc()
            return _error_response(request, exc, request_id, settings.error_findings_limit)
        except Exception:
            logger.exception("Внутренняя ошибка обработки запроса %s", request_id)
            error = AnalyzerUnavailable("Внутренняя ошибка проверки запроса")
            try:
                await audit.write_decision(
                    session_id,
                    request_id,
                    None,
                    catalog.digest,
                    {"type": error.error_type, "message": error.message},
                )
            except AuditUnavailable:
                pass
            REQUESTS.labels(outcome="internal_error").inc()
            return _error_response(request, error, request_id, settings.error_findings_limit)

    return app


app = create_app()
