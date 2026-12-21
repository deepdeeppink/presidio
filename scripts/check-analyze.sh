#!/usr/bin/env bash
# Usage: bash scripts/check-analyze.sh NAMESPACE [ORCHESTRATOR_POD]
# Or set NS and paste the block into a shell with kubectl access.
kubectl -n "${1:-${NS:?Set NS to the orchestrator namespace}}" exec -i \
    "${2:-deployment/guardrails-orchestrator}" -c orchestrator -- python -u - <<'PY'
import asyncio
import logging
import os
import time

from guardrails.config import Settings
from guardrails.errors import AnalyzerUnavailable
from guardrails.models import Segment
from guardrails.presidio import EntityCatalog, PresidioClient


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
    timings = Timings()
    logger = logging.getLogger("httpcore")
    logger.addHandler(timings)
    logger.setLevel(logging.DEBUG)
    print("Source:", os.environ.get("HOSTNAME", "orchestrator"))
    try:
        for field, text in (("model", "model: openai/gpt-5.4-nano"),
                            ("role", "role: user"), ("content", "what model are you?")):
            timings.start = time.monotonic()
            print(time.strftime("%H:%M:%SZ", time.gmtime()), field, f"text_chars={len(text)}")
            try:
                await client.analyze(settings.presidio_rules_url, "presidio_rules", Segment(text, "request", ""))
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
