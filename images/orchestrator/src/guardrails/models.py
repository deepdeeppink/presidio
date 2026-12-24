from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Segment:
    text: str
    source: str
    path: str
    offset: int = 0  # Position of this text after an inline media attachment.


@dataclass(frozen=True)
class Finding:
    entity_type: str
    category: str
    score: float
    recognizer: str
    value: str
    start: int
    end: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "category": self.category,
            "score": self.score,
            "recognizer": self.recognizer,
            "value": self.value,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class SegmentAnalysis:
    layer: str
    segment: Segment
    findings: tuple[Finding, ...]

    @property
    def score(self) -> float:
        return max((finding.score for finding in self.findings), default=0.0)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    final_layer: str
    analyses: tuple[SegmentAnalysis, ...]
    codes: tuple[str, ...] = ()
