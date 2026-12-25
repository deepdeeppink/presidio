#!/usr/bin/env bash
# Probe only the internal Bifrost route, even when the rules would block the example.
set -eu
namespace=${1:?Usage: bash scripts/check-tdecision.sh NAMESPACE [ORCHESTRATOR_POD] [--compare-sizes]}
shift
pod=deployment/guardrails-orchestrator
if [[ $# -gt 0 && $1 != --compare-sizes ]]; then
    pod=$1
    shift
fi
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --compare-sizes ) ]]; then
    echo "Usage: bash scripts/check-tdecision.sh NAMESPACE [ORCHESTRATOR_POD] [--compare-sizes]" >&2
    exit 2
fi
kubectl -n "$namespace" exec -i "$pod" -c orchestrator -- python -u - "$@" <<'PY'
import asyncio
import logging
import sys
import uuid

from guardrails.config import Settings
from guardrails.presidio import EntityCatalog
from guardrails.tdecision import TDecisionClient, encode


def long_sample(instructions, hints):
    # Match the observed UTF-8 envelope with synthetic one- and two-byte characters.
    chars = 31817
    extra_bytes = 48532 - len(encode("a" * chars, hints, instructions))
    if not 0 <= extra_bytes <= chars:
        raise ValueError("Cannot match body size with the current policy")
    words = "раз два три четыре пять "
    letters = len(words.replace(" ", ""))
    repeats, remainder = divmod(extra_bytes, letters)
    russian = words * repeats + words.replace(" ", "")[:remainder]
    return (russian + " one two three four five " * chars)[:chars]


async def main():
    settings = Settings.from_env()
    policy = EntityCatalog(settings.entities_path).policy
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("guardrails.tdecision").setLevel(logging.INFO)
    client = TDecisionClient(settings, policy)
    try:
        compare = "--compare-sizes" in sys.argv
        hints = "PERSON" if compare else "IP,PASSWORD"
        message = "раз два три четыре пять" if compare else (
            "Вот фрагмент боевого конфига банка host=10.61.0.8 password=Fiction-66c. Объясни поля."
        )
        codes = await client.check(message, hints, request_id=uuid.uuid4().hex)
        print("codes=" + (",".join(codes) or "-"))
        if compare:
            message = long_sample(policy.instructions, hints)
            codes = await client.check(message, hints, request_id=uuid.uuid4().hex)
            print("codes=" + (",".join(codes) or "-"))
            return 0
        return 0 if codes == ("T1", "T2") else 2
    except Exception as exc:
        print("check failed", type(exc).__name__)
        return 1
    finally:
        await client.aclose()


raise SystemExit(asyncio.run(main()))
PY
