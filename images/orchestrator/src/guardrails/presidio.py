import asyncio
import logging
from collections import Counter
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import httpx
import yaml

from .config import Settings
from .errors import AnalyzerUnavailable, ConfigurationError
from .metrics import ANALYSIS_DURATION
from .models import Decision, Finding, Segment, SegmentAnalysis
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
    def __init__(self, path: str, *, combo: bool = False):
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
        self.policy = ComboPolicy(document) if combo else None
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
        recognizer = metadata.get("recognizer_name") or entity_type
        return Finding(
            entity_type=entity_type,
            category=self.catalog.categories[entity_type],
            score=score,
            recognizer=recognizer,
            value=segment.text[start:end],
            start=start,
            end=end,
        )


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
        self.combo = None
        if settings.analysis_mode == "combo":
            if client.catalog.policy is None:
                raise ConfigurationError("Отсутствует политика combo")
            self.combo = TDecisionClient(settings, client.catalog.policy)
        self._rules_slots = asyncio.Semaphore(settings.presidio_rules_concurrency)

    async def aclose(self) -> None:
        await self.client.aclose()
        if self.combo is not None:
            await self.combo.aclose()

    async def _analyze_layer(
        self, url: str, layer: str, segments: Iterable[Segment], request_id: str
    ) -> tuple[SegmentAnalysis, ...]:
        # /analyze receives only the text and layer-wide settings. Keep each occurrence's source and path.
        started = perf_counter()
        ordered = tuple(segments)
        unique: dict[str, Segment] = {}
        for segment in ordered:
            unique.setdefault(segment.text, segment)
        rules = layer == "presidio_rules"
        workers = min(len(unique), self.settings.presidio_rules_concurrency if rules else 1)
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
                async with self._rules_slots if rules else nullcontext():
                    result = await self.client.analyze(url, layer, segment, request_id=request_id)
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
        rules = await self._analyze_layer(
            self.settings.presidio_rules_url, "presidio_rules", (s for s in segments if s.text.strip()), request_id
        )
        if any(analysis.score >= self.settings.level_up for analysis in rules):
            if self.combo is not None:
                codes = self.combo.policy.mandatory_codes(rules, self.settings.level_up)
                return Decision(False, "presidio_rules", (), codes)
            return Decision(False, "presidio_rules", rules)

        candidates = [
            analysis.segment
            for analysis in rules
            if analysis.findings and analysis.score >= self.settings.level_down
        ]
        if not candidates:
            return Decision(True, "presidio_rules", rules)

        if self.combo is not None:
            return await self.combo.analyze(segments, rules, request_id=request_id)

        llm = await self._analyze_layer(self.settings.presidio_llm_url, "presidio_llm", candidates, request_id)
        allowed = all(analysis.score < self.settings.level_up for analysis in llm)
        return Decision(allowed, "presidio_llm", llm)
