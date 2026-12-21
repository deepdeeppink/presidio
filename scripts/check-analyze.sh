#!/usr/bin/env bash
# Usage: bash scripts/check-analyze.sh NAMESPACE [ORCHESTRATOR_POD]
# Or set NS and paste the block into a shell with kubectl access.
kubectl -n "${1:-${NS:?Set NS to the orchestrator namespace}}" exec -i \
    "${2:-deployment/guardrails-orchestrator}" -c orchestrator -- python -u - <<'PY'
import asyncio
import json
import logging
import os
import time

from starlette.requests import Request

from guardrails.config import Settings
from guardrails.content import ContentExtractor
from guardrails.errors import AnalyzerUnavailable
from guardrails.presidio import EntityCatalog, PresidioClient
from guardrails.tika import TikaClient


class Timings(logging.Handler):
    def emit(self, record):
        # Never output the HTTP debug message, which can include headers.
        event = record.getMessage().split(" ", 1)[0]
        if event in {
            "connect_tcp.started", "connect_tcp.complete", "connect_tcp.failed",
            "send_request_body.complete", "receive_response_headers.complete",
            "receive_response_headers.failed",
        }:
            print(f"  +{time.monotonic() - self.start:.3f}s {event}")


def causes(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        code = getattr(exc, "errno", None)
        yield type(exc).__name__ + (f"(errno={code})" if code is not None else "")
        if isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        else:
            exc = exc.__cause__ or exc.__context__


async def main():
    settings = Settings.from_env()
    client = PresidioClient(settings, EntityCatalog(settings.entities_path))
    request = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions",
                       "query_string": b"", "headers": [(b"content-type", b"application/json")]})
    body = {"model": "openai/gpt-5.4-nano", "messages": [{"role": "user", "content": "ping again"}], "stream": False}
    segments = await ContentExtractor(settings, TikaClient(settings)).extract(request, json.dumps(body).encode())
    timings = Timings()
    logger = logging.getLogger("httpcore")
    logger.addHandler(timings)
    logger.setLevel(logging.DEBUG)
    print("Source:", os.environ.get("HOSTNAME", "orchestrator"))
    try:
        for segment in segments:
            timings.start = time.monotonic()
            print(time.strftime("%H:%M:%SZ", time.gmtime()), segment.path, f"text_chars={len(segment.text)}")
            try:
                await client.analyze(settings.presidio_rules_url, "presidio_rules", segment)
            except AnalyzerUnavailable as exc:
                print(f"  +{time.monotonic() - timings.start:.3f}s FAILED", " -> ".join(causes(exc)))
                return 1
            print(f"  +{time.monotonic() - timings.start:.3f}s OK")
    finally:
        if hasattr(client, "aclose"):
            await client.aclose()
    return 0


raise SystemExit(asyncio.run(main()))
PY
