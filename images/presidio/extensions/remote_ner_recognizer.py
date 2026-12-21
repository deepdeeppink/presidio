import http.client
import json
import math
import os
from pathlib import Path
from time import monotonic
from typing import List, Optional
import urllib.error
import urllib.request

import yaml
from presidio_analyzer import EntityRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts


class RemoteNerRecognizer(EntityRecognizer):
    def __init__(
        self,
        supported_entities: Optional[List[str]] = None,
        supported_language: str = "ru",
        name: str = "RemoteNerRecognizer",
        **kwargs,
    ):
        entities_path = Path(os.environ.get("ENTITIES_PATH", "/etc/presidio/entities.yaml"))
        document = yaml.safe_load(entities_path.read_text(encoding="utf-8"))
        self.entity_definitions = document["entities"]
        self.ignored_labels = {
            label.casefold() for label in document.get("ner_ignored_labels", [])
        }
        self.label_mappings = {}
        for definition in self.entity_definitions:
            for label in definition.get("ner_labels", []):
                normalized_label = label.casefold()
                entity_type = definition["entity_type"]
                previous = self.label_mappings.get(normalized_label)
                if previous is not None and previous != entity_type:
                    raise ValueError(f"NER label {label} назначен нескольким entity types")
                self.label_mappings[normalized_label] = entity_type
        self.ner_mode = os.environ.get("NER_MODE", "http").lower()
        self.ner_url = os.environ.get("NER_URL")
        self.ner_model = os.environ.get("NER_MODEL")
        self.ner_timeout = float(os.environ.get("NER_TIMEOUT", "120"))
        self.chunk_size = int(os.environ.get("NER_CHUNK_SIZE", "512"))
        self.chunk_overlap = int(os.environ.get("NER_CHUNK_OVERLAP", "128"))
        super().__init__(
            supported_entities=supported_entities or [item["entity_type"] for item in self.entity_definitions],
            supported_language=supported_language,
            name=name,
        )

    def load(self) -> None:
        if self.ner_mode not in {"stub", "http"}:
            raise ValueError("NER_MODE должен быть stub или http")
        if self.ner_mode == "http" and (not self.ner_url or not self.ner_model):
            raise ValueError("Для NER_MODE=http требуются NER_URL и NER_MODEL")
        if not math.isfinite(self.ner_timeout) or self.ner_timeout <= 0:
            raise ValueError("NER_TIMEOUT должен быть положительным числом")
        if not 0 < self.chunk_overlap < self.chunk_size:
            raise ValueError("Требуется 0 < NER_CHUNK_OVERLAP < NER_CHUNK_SIZE")

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts: Optional[NlpArtifacts] = None,
    ) -> List[RecognizerResult]:
        if self.ner_mode == "stub":
            raise RuntimeError("Remote NER recognizer находится в режиме stub")

        # A word-boundary chunker can exceed the limit on long URLs or unbroken text.
        remaining = self.ner_timeout
        deadline = monotonic() + remaining
        results = []
        for offset in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[offset:offset + self.chunk_size]
            try:
                document = self._request(chunk, remaining)
                results.extend(self._parse_results(document, chunk, entities, offset))
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise RuntimeError("Истёк NER_TIMEOUT")
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(
                    f"{exc} (offset={offset}, chunk_chars={len(chunk)}, text_chars={len(text)})"
                ) from exc
            if offset + len(chunk) == len(text):
                break

        # Presidio keeps the highest score for a repeated span in the overlap.
        if len(text) > self.chunk_size:
            results = self.remove_duplicates(results)
        return sorted(results, key=lambda result: (result.start, result.end, result.entity_type))

    def _parse_results(
        self, document: dict, text: str, entities: List[str], offset: int
    ) -> List[RecognizerResult]:
        results = []
        for item in document["results"]:
            for label, findings in item["entities"].items():
                if not isinstance(label, str) or not isinstance(findings, list):
                    raise ValueError("Некорректные entities в ответе NER")
                normalized_label = label.casefold()
                entity_type = self.label_mappings.get(normalized_label)
                if entity_type is None and normalized_label not in self.ignored_labels:
                    raise ValueError("Неизвестная NER label")

                for finding in findings:
                    start, end, score = self._validate_finding(finding, text)
                    if entity_type is None or (entities and entity_type not in entities):
                        continue
                    results.append(
                        RecognizerResult(
                            entity_type=entity_type,
                            start=offset + start,
                            end=offset + end,
                            score=score,
                        )
                    )

        return results

    def _request(self, text: str, timeout: float) -> dict:
        body = json.dumps({"model": self.ner_model, "text": text}).encode()
        request = urllib.request.Request(
            f"{self.ner_url.rstrip('/')}/v1/pii",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"NER /v1/pii вернул HTTP {response.status}")
                payload = response.read()
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RuntimeError(f"NER /v1/pii вернул HTTP {exc.code}") from exc
        except (OSError, http.client.HTTPException) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            raise RuntimeError(f"Ошибка вызова NER /v1/pii ({type(reason).__name__})") from exc

        try:
            document = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("NER вернул некорректный JSON") from exc

        if not isinstance(document, dict) or document.get("model") != self.ner_model:
            raise ValueError("Некорректный ответ NER: model не совпадает с NER_MODEL")
        results = document.get("results")
        if not isinstance(results, list) or not results:
            raise ValueError("Некорректный ответ NER: results должен быть непустым списком")
        for item in results:
            if not isinstance(item, dict) or not isinstance(item.get("entities"), dict):
                raise ValueError("Некорректный ответ NER: отсутствует объект entities")
        return document

    @staticmethod
    def _validate_finding(finding: dict, text: str) -> tuple[int, int, float]:
        if not isinstance(finding, dict):
            raise ValueError("Некорректная находка NER")
        start = finding.get("start")
        end = finding.get("end")
        score = finding.get("confidence")
        value = finding.get("text")
        if type(start) is not int or type(end) is not int:
            raise ValueError("Offsets находки NER должны быть целыми числами")
        if type(score) not in {int, float} or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Confidence находки NER должен быть числом от 0 до 1")
        if not isinstance(value, str) or not 0 <= start < end <= len(text):
            raise ValueError("Некорректные text или offsets находки NER")
        if text[start:end] != value:
            raise ValueError("Text находки NER не совпадает с исходным текстом по offsets")
        return start, end, float(score)
