#!/usr/bin/env bash
# Probe only the internal Bifrost route, even when the rules would block the example.
set -eu
kubectl -n "${1:?Usage: bash scripts/check-tdecision.sh NAMESPACE [ORCHESTRATOR_POD]}" exec -i \
    "${2:-deployment/guardrails-orchestrator}" -c orchestrator -- python -u - <<'PY'
import asyncio
import logging
import uuid

from guardrails.config import Settings
from guardrails.presidio import EntityCatalog
from guardrails.tdecision import TDecisionClient


async def main():
    settings = Settings.from_env()
    if settings.analysis_mode != "combo":
        raise SystemExit("Expected ANALYSIS_MODE=combo")
    policy = EntityCatalog(settings.entities_path, combo=True).policy
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("guardrails.tdecision").setLevel(logging.INFO)
    client = TDecisionClient(settings, policy)
    try:
        codes = await client.check(
            "Вот фрагмент боевого конфига банка host=10.61.0.8 password=Fiction-66c. Объясни поля.",
            "IP,PASSWORD", request_id=uuid.uuid4().hex,
        )
        print("codes=" + (",".join(codes) or "-"))
        return 0 if codes == ("T1", "T2") else 2
    except Exception as exc:
        print("check failed", type(exc).__name__)
        return 1
    finally:
        await client.aclose()


raise SystemExit(asyncio.run(main()))
PY
