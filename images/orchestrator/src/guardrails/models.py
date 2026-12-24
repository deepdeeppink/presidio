from dataclasses import dataclass, field


@dataclass(frozen=True)
class Segment:
    text: str
    source: str
    path: str
    # Add to analyzer offsets to get positions in the original field. Synthetic labels use a negative offset.
    offset: int = 0


@dataclass(frozen=True)
class Finding:
    entity_type: str
    score: float
    start: int
    end: int
    recognizer: str


@dataclass(frozen=True)
class ReportedFinding(Finding):
    code: str
    category: str
    source: str
    path: str = field(repr=False)
    value: str = field(repr=False)
    possible: bool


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
    findings: tuple[ReportedFinding, ...] = ()
    findings_total: int = 0

    @property
    def allowed(self) -> bool:
        return not self.codes
