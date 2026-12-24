import asyncio
import logging
from collections import Counter
from collections.abc import Iterable
from heapq import nsmallest
from pathlib import Path
from time import perf_counter

import httpx
import yaml

from .config import Settings
from .errors import AnalyzerUnavailable, ConfigurationError
from .metrics import ANALYSIS_DURATION
from .models import Decision, Finding, ReportedFinding, Segment, SegmentAnalysis
from .net import strict_json
from .tdecision import ComboPolicy, TDecisionClient


_CATEGORIES = {"PERSONAL_DATA", "BANKING_SECRET", "TECHNICAL_DATA"}
logger = logging.getLogger(__name__)


def _network_cause(error: BaseException) -> BaseException:
    # HTTPX and httpcore wrap the OS error. Never log the exception message or URL.
    seen = set()
    while id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        elif isinstance(error, TimeoutError) or (isinstance(error, OSError) and error.errno is not None):
            break
        elif cause := error.__cause__ or error.__context__:
            error = cause
        else:
            break
    return error


class EntityCatalog:
    def __init__(self, path: str):
        try:
            raw = Path(path).read_bytes()
            document = yaml.safe_load(raw)
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigurationError(f"Не удалось загрузить entities.yaml: {exc}") from exc
        if not isinstance(document, dict) or not isinstance(document.get("entities"), list):
            raise ConfigurationError("entities.yaml должен содержать список entities")
        self.categories: dict[str, str] = {}
        for item in document["entities"]:
            if not isinstance(item, dict) or not {"entity_type", "category", "description", "example"} <= set(item):
                raise ConfigurationError("Некорректное описание сущности")
            entity_type = item["entity_type"]
            if not isinstance(entity_type, str) or item["category"] not in _CATEGORIES or entity_type in self.categories:
                raise ConfigurationError(f"Некорректный или повторяющийся entity_type: {entity_type}")
            self.categories[entity_type] = item["category"]
        self.names = tuple(self.categories)
        if not self.names:
            raise ConfigurationError("Пустой каталог сущностей")
        self.policy = ComboPolicy(document)
        self.allow_list = document.get("ip_allowlist", [])
        if not isinstance(self.allow_list, list) or not all(isinstance(item, str) for item in self.allow_list):
            raise ConfigurationError("ip_allowlist должен быть списком строк")


class PresidioClient:
    def __init__(self, settings: Settings, catalog: EntityCatalog):
        self.settings = settings
        self.catalog = catalog
        self._clients: dict[str, httpx.AsyncClient] = {}

    def _client(self, base_url: str) -> httpx.AsyncClient:
        if base_url not in self._clients:
            # Only retry connection establishment, never replay a submitted /analyze.
            transport = httpx.AsyncHTTPTransport(
                verify=self.settings.ssl_context(base_url, self.settings.presidio_tls_verify),
                trust_env=False,
                retries=2,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=1.0),
            )
            timeout = self.settings.presidio_timeout
            self._clients[base_url] = httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
                trust_env=False,
            )
        return self._clients[base_url]

    async def aclose(self) -> None:
        await asyncio.gather(*(client.aclose() for client in self._clients.values()))
        self._clients.clear()

    async def analyze(
        self, base_url: str, layer: str, segment: Segment, *, request_id: str = "-"
    ) -> SegmentAnalysis:
        started = perf_counter()
        try:
            async with asyncio.timeout(self.settings.presidio_timeout):
                response = await self._client(base_url).post(
                    f"{base_url}/analyze",
                    json={
                        "text": segment.text,
                        "language": "ru",
                        "entities": list(self.catalog.names),
                        "score_threshold": 0,
                        "allow_list": self.catalog.allow_list,
                        "return_decision_process": False,
                    },
                )
        except (httpx.HTTPError, OSError) as exc:
            cause = _network_cause(exc)
            logger.warning(
                "Сбой /analyze layer=%s source=%s text_chars=%d elapsed=%.3fs error=%s "
                "cause=%s errno=%s request_id=%s",
                layer, segment.source, len(segment.text), perf_counter() - started, type(exc).__name__,
                type(cause).__name__, getattr(cause, "errno", None), request_id,
            )
            raise AnalyzerUnavailable(f"{layer} недоступен") from exc
        finally:
            ANALYSIS_DURATION.labels(layer=layer).observe(perf_counter() - started)
        if response.status_code != 200:
            raise AnalyzerUnavailable(f"{layer} вернул HTTP {response.status_code}")
        try:
            document = strict_json(response.content)
            if not isinstance(document, list):
                raise ValueError("Ответ должен быть списком")
            findings = tuple(self._finding(item, segment) for item in document)
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise AnalyzerUnavailable(f"{layer} вернул невалидный результат") from exc
        return SegmentAnalysis(layer, segment, findings)

    def _finding(self, item, segment: Segment) -> Finding:
        if not isinstance(item, dict):
            raise ValueError("Некорректная находка")
        entity_type = item["entity_type"]
        if entity_type not in self.catalog.categories:
            raise ValueError("Неизвестный entity_type")
        start, end = item["start"], item["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(segment.text):
            raise ValueError("Некорректные offsets")
        score = item["score"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("Некорректный score")
        metadata = item.get("recognition_metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("Некорректные метаданные распознавателя")
        recognizer = metadata.get("recognizer_name") or entity_type
        if not isinstance(recognizer, str):
            raise ValueError("Некорректное имя распознавателя")
        return Finding(entity_type, score, start, end, recognizer)


def _field_group(segment: Segment) -> str:
    # Never log arbitrary JSON keys, tool arguments or filenames.
    if segment.source in {"tool_result", "attachment"}:
        return segment.source
    parts = segment.path.split("/", 4)
    if len(parts) < 2:
        return "other"
    key = parts[1]
    if key == "messages" and len(parts) >= 4 and parts[3] == "content":
        return "messages.content"
    if key in {"input", "prompt"}:
        return key
    return "other"


class Cascade:
    def __init__(self, settings: Settings, client: PresidioClient):
        self.settings = settings
        self.client = client
        self.combo = TDecisionClient(settings, client.catalog.policy)
        self._rules_slots = asyncio.Semaphore(settings.presidio_rules_concurrency)

    async def aclose(self) -> None:
        await asyncio.gather(self.client.aclose(), self.combo.aclose())

    async def _analyze_rules(
        self, segments: Iterable[Segment], request_id: str
    ) -> tuple[SegmentAnalysis, ...]:
        layer = "presidio_rules"
        started = perf_counter()
        ordered = tuple(segments)
        unique: dict[str, Segment] = {}
        for segment in ordered:
            unique.setdefault(segment.text, segment)
        workers = min(len(unique), self.settings.presidio_rules_concurrency)
        counts = Counter(_field_group(segment) for segment in ordered)
        logger.info(
            "request_id=%s stage=%s start segments=%d unique=%d workers=%d fields=%s",
            request_id, layer, len(ordered), len(unique), workers,
            ",".join(f"{key}={value}" for key, value in counts.items()) or "-",
        )
        pending = iter(unique.values())
        findings_by_text: dict[str, tuple[Finding, ...]] = {}

        async def worker() -> None:
            # Only the bounded set of workers consumes the shared iterator, on one event loop.
            for segment in pending:
                async with self._rules_slots:
                    result = await self.client.analyze(
                        self.settings.presidio_rules_url, layer, segment, request_id=request_id,
                    )
                    findings_by_text[segment.text] = result.findings

        try:
            if workers <= 1:
                await worker()
            else:
                try:
                    async with asyncio.TaskGroup() as group:
                        for _ in range(workers):
                            group.create_task(worker())
                except* AnalyzerUnavailable as failures:
                    raise failures.exceptions[0]
        finally:
            if len(findings_by_text) != len(unique):
                logger.warning(
                    "request_id=%s stage=%s stopped completed=%d planned=%d elapsed=%.3fs",
                    request_id, layer, len(findings_by_text), len(unique), perf_counter() - started,
                )
        logger.info(
            "request_id=%s stage=%s done calls=%d elapsed=%.3fs",
            request_id, layer, len(findings_by_text), perf_counter() - started,
        )
        return tuple(SegmentAnalysis(layer, segment, findings_by_text[segment.text]) for segment in ordered)

    async def analyze(self, segments: tuple[Segment, ...], *, request_id: str = "-") -> Decision:
        rules = await self._analyze_rules((s for s in segments if s.text.strip()), request_id)
        maximum = max((result.score for result in rules if result.findings), default=None)
        if maximum is None or maximum < self.settings.level_down:
            return Decision("presidio_rules")
        codes = self.combo.policy.mandatory_codes(rules, self.settings.level_up)
        if codes:
            layer = "presidio_rules"
        else:
            layer = "tdecision"
            codes = await self.combo.analyze(segments, rules, request_id=request_id)
        if not codes or not self.settings.error_findings_limit:
            return Decision(layer, codes)
        return self._explain_block(layer, codes, rules)

    def _explain_block(
        self, layer: str, codes: tuple[str, ...], rules: tuple[SegmentAnalysis, ...],
    ) -> Decision:
        # T-Decision classifies the entire request. Only Presidio supplies actual spans.
        possible = layer == "tdecision"
        reported = []
        total = 0
        for analysis in rules:
            segment = analysis.segment
            # Several recognizers can report the same span. Keep one excerpt and all decision codes.
            matches: dict[tuple[int, int], Finding] = {}
            for finding in analysis.findings:
                code = self.combo.policy.codes[finding.entity_type]
                if code not in codes:
                    continue
                if not possible and not self.combo.policy.is_mandatory(finding, self.settings.level_up):
                    continue
                start = max(0, segment.offset + finding.start)
                end = segment.offset + finding.end
                if end <= start:  # The match covers only a synthetic field label.
                    continue
                key = (start, end)
                if key not in matches or finding.score > matches[key].score:
                    matches[key] = finding
            total += len(matches)
            remaining = self.settings.error_findings_limit - len(reported)
            if not remaining:
                continue
            for start, end in nsmallest(remaining, matches):
                finding = matches[start, end]
                reported.append(ReportedFinding(
                    code=self.combo.policy.codes[finding.entity_type], possible=possible,
                    entity_type=finding.entity_type,
                    category=self.client.catalog.categories[finding.entity_type],
                    score=finding.score, recognizer=finding.recognizer,
                    source=segment.source, path=segment.path, start=start, end=end,
                    value=segment.text[start - segment.offset:end - segment.offset],
                ))
        return Decision(layer, codes, tuple(reported), total)
