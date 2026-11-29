import os
from pathlib import Path
from typing import List, Optional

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
        self.ner_mode = os.environ.get("NER_MODE", "stub").lower()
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

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts: Optional[NlpArtifacts] = None,
    ) -> List[RecognizerResult]:
        raise RuntimeError("Remote NER recognizer не реализован: неизвестна схема ответа /v1/pii")
