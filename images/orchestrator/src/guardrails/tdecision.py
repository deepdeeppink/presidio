import asyncio
import json
import logging
import math
import re
from bisect import bisect_right
from collections.abc import Iterator
from time import perf_counter

import httpx

from .config import Settings
from .errors import ConfigurationError, TDecisionUnavailable
from .metrics import ANALYSIS_DURATION
from .models import Finding, Segment, SegmentAnalysis
from .net import strict_json


logger = logging.getLogger(__name__)
PATH = "/openai_passthrough/v1/systemone"
CHUNK_OVERLAP = 256
RULES = ("P1", "B1", "T1", "T2")
CODES = {
    f"C{i}": tuple(code for bit, code in enumerate(RULES) if i & (1 << bit))
    for i in range(16)
}
CRITERIA = {key: ", ".join(codes) or "No violations" for key, codes in CODES.items()}


class ComboPolicy:
    def __init__(self, catalog: dict):
        config = catalog.get("combo")
        if not isinstance(config, dict):
            raise ConfigurationError("В entities.yaml отсутствует политика combo")
        self.version = config.get("version")
        self.instructions = config.get("instructions")
        self.reasons = config.get("reasons")
        if not isinstance(self.version, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", self.version):
            raise ConfigurationError("Некорректная версия правил combo")
        if not isinstance(self.instructions, str) or not all(f"\n{code}: " in self.instructions for code in RULES):
            raise ConfigurationError("Не задана полная инструкция combo")
        if (not isinstance(self.reasons, dict) or set(self.reasons) != set(RULES)
                or not all(isinstance(s, str) and s.strip() for s in self.reasons.values())):
            raise ConfigurationError("Требуются объяснения для всех кодов combo")
        self.codes = {}
        self.hints = {}
        self.requires_confirmation: set[str] = set()
        for entity in catalog["entities"]:
            name = entity["entity_type"]
            code = entity.get("combo_code")
            hint = entity.get("detector_hint", name)
            if code not in RULES or not isinstance(hint, str) or not re.fullmatch(r"[A-Z0-9_]+", hint):
                raise ConfigurationError(f"Некорректная политика combo для {name}")
            self.codes[name] = code
            self.hints[name] = hint
            confirm = entity.get("requires_confirmation", False)
            if not isinstance(confirm, bool):
                raise ConfigurationError(f"requires_confirmation должен быть логическим значением для {name}")
            if confirm:
                self.requires_confirmation.add(name)

    def is_mandatory(self, finding: Finding, level_up: float) -> bool:
        return finding.score >= level_up and finding.entity_type not in self.requires_confirmation

    def mandatory_codes(self, rules: tuple[SegmentAnalysis, ...], level_up: float) -> tuple[str, ...]:
        mandatory = {
            self.codes[finding.entity_type]
            for analysis in rules for finding in analysis.findings if self.is_mandatory(finding, level_up)
        }
        return tuple(code for code in RULES if code in mandatory)


def encode(message: str, hints: str, instructions: str) -> bytes:
    state = json.dumps({"detector_hints": hints, "message": message}, ensure_ascii=False)
    question = {"type": "choice", "instructions": instructions, "criteria": CRITERIA}
    body = {"state": state, "questions": {"rules": question}}
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def chunks(message: str, hints: str, instructions: str, limit: int) -> Iterator[str]:
    # Measure the actual double-encoded JSON. Each additional character increases its size.
    start = 0
    while True:
        end = min(start + limit, len(message))
        if len(encode(message[start:end], hints, instructions)) <= limit:
            yield message[start:end]
            return

        def body_size(length: int) -> int:
            return len(encode(message[start:start + length], hints, instructions))

        length = bisect_right(range(1, end - start + 1), limit, key=body_size)
        if length <= CHUNK_OVERLAP:
            raise TDecisionUnavailable("Недостаточно места для фрагмента T-Decision")
        end = start + length
        # Prefer a nearby line break without sacrificing the overlap or forward progress.
        boundary = message.rfind("\n", max(start + CHUNK_OVERLAP, end - 128), end)
        if boundary >= 0:
            end = boundary + 1
        yield message[start:end]
        start = end - CHUNK_OVERLAP


def decode(document: object) -> tuple[str, ...]:
    answers = document.get("answers") if isinstance(document, dict) else None
    if not isinstance(answers, dict) or set(answers) != {"rules"}:
        raise ValueError("answers")
    answer = answers["rules"]
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise ValueError("type")
    choice = answer.get("choice")
    if not isinstance(choice, str) or choice not in CODES:
        raise ValueError("choice")
    p = answer.get("probabilities")
    if not isinstance(p, dict) or p.keys() != CODES.keys():
        raise ValueError("probabilities")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in p.values()):
        raise ValueError("range")
    if abs(math.fsum(p.values()) - 1) > 0.0001 or p[choice] != max(p.values()):
        raise ValueError("distribution")
    return CODES[choice]


class TDecisionClient:
    def __init__(self, settings: Settings, policy: ComboPolicy):
        self.policy = policy
        self.settings = settings
        self._client = httpx.AsyncClient(
            verify=settings.ssl_context(settings.bifrost_url),
            trust_env=False,
            follow_redirects=False,
            timeout=settings.tdecision_timeout,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check(self, message: str, hints: str, *, request_id: str) -> tuple[str, ...]:
        findings = set()
        try:
            # One deadline covers the entire decision, including connection pool waits.
            async with asyncio.timeout(self.settings.tdecision_timeout):
                parts = chunks(message, hints, self.policy.instructions, self.settings.tdecision_chunk_bytes)
                for index, part in enumerate(parts, 1):
                    codes = await self._check_chunk(part, hints, request_id, index)
                    findings.update(codes)
        except TimeoutError as exc:
            raise TDecisionUnavailable("Истекло время проверки T-Decision") from exc
        return tuple(code for code in RULES if code in findings)

    async def _check_chunk(self, message: str, hints: str, request_id: str, index: int) -> tuple[str, ...]:
        started = perf_counter()
        status = "-"
        outcome = "error"
        body = encode(message, hints, self.policy.instructions)
        try:
            response = await self._client.post(
                self.settings.bifrost_url + PATH,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Request-Id": request_id,
                    "x-model-provider": "tdecision",
                    "x-bf-vk": self.settings.bifrost_vk,
                },
            )
            status = response.status_code
            if status != 200:
                raise TDecisionUnavailable("Ошибка HTTP T-Decision")
            result = decode(strict_json(response.content))
            outcome = "ok"
            return result
        except (httpx.HTTPError, OSError, ValueError, RecursionError) as exc:
            outcome = type(exc).__name__
            raise TDecisionUnavailable("Проверка T-Decision не завершена") from exc
        finally:
            elapsed = perf_counter() - started
            ANALYSIS_DURATION.labels(layer="tdecision").observe(elapsed)
            logger.log(
                logging.INFO if outcome == "ok" else logging.WARNING,
                "request_id=%s stage=tdecision rules=%s status=%s outcome=%s elapsed=%.3fs "
                "chunk=%d message_chars=%d body_bytes=%d",
                request_id, self.policy.version, status, outcome, elapsed,
                index, len(message), len(body),
            )

    async def analyze(
        self, segments: tuple[Segment, ...], rules: tuple[SegmentAnalysis, ...], *, request_id: str,
    ) -> tuple[str, ...]:
        # Mandatory bans have already stopped the request in Cascade.
        hints = {self.policy.hints[f.entity_type] for result in rules for f in result.findings}
        message = "\n".join(segment.text for segment in segments)
        return await self.check(message, ",".join(sorted(hints)) or "-", request_id=request_id)
