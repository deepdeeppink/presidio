#!/usr/bin/env bash
# Run only the local cascade. An allowed test message never reaches the target LLM.
set -eu
kubectl -n "${1:?Usage: bash scripts/check-person.sh NAMESPACE [ORCHESTRATOR_POD]}" exec -i \
    "${2:-deployment/guardrails-orchestrator}" -c orchestrator -- python -u - <<'PY'
import asyncio
import uuid

from guardrails.config import Settings
from guardrails.models import Segment
from guardrails.presidio import Cascade, EntityCatalog, PresidioClient


async def main():
    settings = Settings.from_env()
    catalog = EntityCatalog(settings.entities_path)
    cascade = Cascade(settings, PresidioClient(settings, catalog))
    failed = False
    try:
        for name, text, expected, layer in (
            ("ordinary", "Как собрать проект", (), "presidio_rules"),
            ("nickname", "Серёга", (), None),
            ("given_name", "Сергей Иванович", (), None),
            ("surname", "Фамилия: Петров. Это наш сотрудник.", ("P1",), "tdecision"),
        ):
            decision = await cascade.analyze((Segment(text, "request", "/input"),), request_id=uuid.uuid4().hex)
            ok = decision.codes == expected and (layer is None or decision.final_layer == layer)
            failed |= not ok
            print(f"case={name} layer={decision.final_layer} codes={','.join(decision.codes) or '-'} "
                  f"result={'ok' if ok else 'unexpected'}")
        return 2 if failed else 0
    finally:
        await cascade.aclose()


try:
    raise SystemExit(asyncio.run(main()))
except Exception as exc:
    print("check failed", type(exc).__name__)
    raise SystemExit(1)
PY
