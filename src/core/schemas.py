"""Typed schemas for progressive reasoning outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class PosteriorState:
    posterior: Dict[str, float]
    confidence: float


@dataclass
class IterationTrace:
    round_index: int
    selected_slices: List[int] = field(default_factory=list)
    roi_hints: List[str] = field(default_factory=list)
    posterior_before: Dict[str, float] = field(default_factory=dict)
    posterior_after: Dict[str, float] = field(default_factory=dict)
    confidence_after: float = 0.0
    evidence: List[str] = field(default_factory=list)


@dataclass
class DiagnosisOutput:
    case_id: str
    diagnosis: str
    posterior: Dict[str, float]
    confidence_value: float
    confidence_level: str
    key_findings: List[str]
    reasoning: str
    rounds_used: int
    stopped_by_threshold: bool

    def to_dict(self) -> Dict:
        return asdict(self)
