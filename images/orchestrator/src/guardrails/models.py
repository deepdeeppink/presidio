from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    text: str
    source: str
    path: str
    offset: int = 0  # Position of this text after an inline media attachment.


@dataclass(frozen=True)
class Finding:
    entity_type: str
    score: float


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
    final_layer: str
    codes: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return not self.codes
