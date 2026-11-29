from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Segment:
    text: str
    source: str
    path: str


@dataclass(frozen=True)
class Attachment:
    name: str
    content_type: str
    data: bytes


@dataclass(frozen=True)
class ExtractionResult:
    segments: tuple[Segment, ...]
    attachments: tuple[Attachment, ...]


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

    def as_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "source": self.segment.source,
            "path": self.segment.path,
            "score": self.score,
            "findings": [finding.as_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class Decision:
    allowed: bool
    final_layer: str
    analyses: tuple[SegmentAnalysis, ...]

    @property
    def findings(self) -> tuple[tuple[SegmentAnalysis, Finding], ...]:
        return tuple(
            (analysis, finding)
            for analysis in self.analyses
            for finding in analysis.findings
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "final_layer": self.final_layer,
            "analyses": [analysis.as_dict() for analysis in self.analyses],
        }
