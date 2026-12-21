import json
import logging
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

import httpx
import yaml

from .config import Settings
from .errors import AnalyzerUnavailable, ConfigurationError
from .metrics import ANALYSIS_DURATION
from .models import Decision, Finding, Segment, SegmentAnalysis


_CATEGORIES = {"PERSONAL_DATA", "BANKING_SECRET", "TECHNICAL_DATA"}
logger = logging.getLogger(__name__)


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
        self.allow_list = document.get("ip_allowlist", [])
        if not isinstance(self.allow_list, list) or not all(isinstance(item, str) for item in self.allow_list):
            raise ConfigurationError("ip_allowlist должен быть списком строк")


class PresidioClient:
    def __init__(self, settings: Settings, catalog: EntityCatalog):
        self.settings = settings
        self.catalog = catalog

    async def analyze(self, base_url: str, layer: str, segment: Segment) -> SegmentAnalysis:
        started = perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.presidio_timeout,
                verify=self.settings.ssl_context(base_url, self.settings.presidio_tls_verify),
                trust_env=False,
            ) as client:
                response = await client.post(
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
            logger.warning(
                "Сбой /analyze layer=%s source=%s text_chars=%d elapsed=%.3fs error=%s",
                layer, segment.source, len(segment.text), perf_counter() - started, type(exc).__name__,
            )
            raise AnalyzerUnavailable(f"{layer} недоступен") from exc
        finally:
            ANALYSIS_DURATION.labels(layer=layer).observe(perf_counter() - started)
        if response.status_code >= 400:
            raise AnalyzerUnavailable(f"{layer} вернул HTTP {response.status_code}")
        try:
            document = response.json()
            if not isinstance(document, list):
                raise ValueError("Ответ должен быть списком")
            findings = tuple(self._finding(item, segment) for item in document)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise AnalyzerUnavailable(f"{layer} вернул невалидный результат") from exc
        return SegmentAnalysis(layer, segment, findings)

    def _finding(self, item, segment: Segment) -> Finding:
        if not isinstance(item, dict):
            raise ValueError("Некорректная находка")
        entity_type = item["entity_type"]
        if entity_type not in self.catalog.categories:
            raise ValueError("Неизвестный entity_type")
        start, end = item["start"], item["end"]
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(segment.text):
            raise ValueError("Некорректные offsets")
        score = float(item["score"])
        if not 0 <= score <= 1:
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


class Cascade:
    def __init__(self, settings: Settings, client: PresidioClient):
        self.settings = settings
        self.client = client

    async def _analyze_layer(
        self, url: str, layer: str, segments: Iterable[Segment]
    ) -> tuple[SegmentAnalysis, ...]:
        # /analyze receives only the text and layer-wide settings. Keep each occurrence's source and path.
        findings_by_text: dict[str, tuple[Finding, ...]] = {}
        analyses = []
        for segment in segments:
            cached = findings_by_text.get(segment.text)
            if cached is None:
                result = await self.client.analyze(url, layer, segment)
                findings_by_text[segment.text] = result.findings
            else:
                result = SegmentAnalysis(layer, segment, cached)
            analyses.append(result)
        return tuple(analyses)

    async def analyze(self, segments: tuple[Segment, ...]) -> Decision:
        rules = await self._analyze_layer(
            self.settings.presidio_rules_url, "presidio_rules", (s for s in segments if s.text.strip())
        )
        if any(analysis.score >= self.settings.level_up for analysis in rules):
            return Decision(False, "presidio_rules", rules)

        candidates = [
            analysis.segment
            for analysis in rules
            if analysis.findings and analysis.score >= self.settings.level_down
        ]
        if not candidates:
            return Decision(True, "presidio_rules", rules)

        llm = await self._analyze_layer(self.settings.presidio_llm_url, "presidio_llm", candidates)
        allowed = all(analysis.score < self.settings.level_up for analysis in llm)
        return Decision(allowed, "presidio_llm", llm)
