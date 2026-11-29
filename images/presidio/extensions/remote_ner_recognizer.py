import http.client
import json
import math
import os
from pathlib import Path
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
        document = yaml.safe_load(entities_path.read_text())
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

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts: Optional[NlpArtifacts] = None,
    ) -> List[RecognizerResult]:
        if self.ner_mode == "stub":
            raise RuntimeError("Remote NER recognizer находится в режиме stub")

        document = self._request(text)
        results = []
        for item in document["results"]:
            for label, findings in item["entities"].items():
                if not isinstance(label, str) or not isinstance(findings, list):
                    raise ValueError("Некорректные entities в ответе NER")
                normalized_label = label.casefold()
                entity_type = self.label_mappings.get(normalized_label)
                if entity_type is None and normalized_label not in self.ignored_labels:
                    raise ValueError(f"Неизвестная NER label: {label}")

                for finding in findings:
                    start, end, score = self._validate_finding(finding, text)
                    if entity_type is None or (entities and entity_type not in entities):
                        continue
                    results.append(
                        RecognizerResult(
                            entity_type=entity_type,
                            start=start,
                            end=end,
                            score=score,
                        )
                    )

        results.sort(key=lambda result: (result.start, result.end, result.entity_type))
        return results

    def _request(self, text: str) -> dict:
        body = json.dumps({"model": self.ner_model, "text": text}).encode()
        request = urllib.request.Request(
            f"{self.ner_url.rstrip('/')}/v1/pii",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.ner_timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"NER вернул HTTP {response.status}")
                payload = response.read()
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise RuntimeError("Ошибка вызова NER /v1/pii") from exc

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
