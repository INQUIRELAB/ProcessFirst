"""Interface for precursor-prediction experts.

The user's graph-conditioned sequence-generation model (Dataset G in the project brief) is not
present on this machine. Any implementation that satisfies ``PrecursorPredictor`` can be
registered without changes to the planner. ``UserGraphModelAdapter`` documents exactly which
artifacts are required and raises ``PrecursorModelUnavailable`` until they are provided; it never
returns predictions of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class PrecursorCandidate:
    precursors: tuple[str, ...]
    score: float                 # model log-probability (not a physical success probability)
    rank: int
    per_element_choice: dict[str, str] = field(default_factory=dict)


@dataclass
class PrecursorPrediction:
    target: str
    candidates: list[PrecursorCandidate]
    model_id: str
    applicability: dict = field(default_factory=dict)


class PrecursorPredictor(Protocol):
    model_id: str

    def predict(self, target: str, k: int = 10, available: set[str] | None = None,
                exclude: set[str] | None = None) -> PrecursorPrediction: ...


class PrecursorModelUnavailable(RuntimeError):
    pass


class UserGraphModelAdapter:
    """Adapter slot for the user's existing graph-conditioned precursor generator."""

    REQUIRED_ARTIFACTS = (
        "model source code (architecture definition and graph featuriser)",
        "trained checkpoint weights",
        "precursor vocabulary / tokenizer used at training time",
        "dataset split definition used for the published baseline",
        "baseline metric files for reproduction",
    )
    model_id = "user_graph_conditioned_generator"

    def __init__(self, root: Path | None = None):
        self.root = root
        if root is None or not Path(root).exists():
            raise PrecursorModelUnavailable(
                "User graph-conditioned precursor model not found. Required artifacts: "
                + "; ".join(self.REQUIRED_ARTIFACTS))
        raise PrecursorModelUnavailable(
            f"Artifacts directory {root} exists but no loader has been implemented for its format; "
            "provide the model source so the adapter can be written against the real architecture.")

    def predict(self, target, k=10, available=None, exclude=None):  # pragma: no cover - unreachable
        raise PrecursorModelUnavailable("adapter not initialised")
