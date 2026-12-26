"""Strongly-typed schemas for benchmark provenance, thermal condition attribution,
and scope-aware benchmark eligibility.

Ensures every benchmark manifest entry retains:
- Immutable record_id and original raw_id
- Source dataset identifier
- Original verified DOI
- Publisher-confirmed title and journal (when available)
- Canonical target formula and original raw formula
- Literature precursors and source evidence
- Multi-stage thermal processing breakdown
- Synthesis method classification
- Eligibility classification and root-cause reasons
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SynthesisMethod(str, Enum):
    """Explicit synthesis-method taxonomy."""
    BULK_SOLID_STATE = "bulk_solid_state"
    ARC_OR_INDUCTION_MELTING = "arc_or_induction_melting"
    MELT_QUENCHING = "melt_quenching"
    MOLTEN_FLUX_GROWTH = "molten_flux_growth"
    CHEMICAL_VAPOR_TRANSPORT = "chemical_vapor_transport"
    THIN_FILM_OR_COATING = "thin_film_or_coating"
    SOLUTION_SOL_GEL_HYDROTHERMAL = "solution_sol_gel_hydrothermal"
    UNKNOWN = "unknown"


class ThermalStage(str, Enum):
    """Thermal stage classification for experimental actions."""
    CALCINATION = "calcination"
    SINTERING = "sintering"
    SYNTHESIS_REACTION = "synthesis_reaction"
    PREHEATING_DRYING = "preheating_drying"
    ANNEALING = "annealing"
    MELTING = "melting"
    CRYSTAL_GROWTH = "crystal_growth"
    FLUX_DECANTING = "flux_decanting"
    CHARACTERIZATION_TESTING = "characterization_testing"
    UNKNOWN = "unknown"


class BenchmarkEligibility(str, Enum):
    """Rigorous 5-tier eligibility classification for benchmark evaluation."""
    VERIFIED_REACTION_LEVEL = "VERIFIED_REACTION_LEVEL"
    VERIFIED_MATERIAL_ONLY = "VERIFIED_MATERIAL_ONLY"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    EXTRACTION_CORRUPTION = "EXTRACTION_CORRUPTION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass
class AttributedThermalStage:
    """A distinct thermal stage attributed with source evidence."""
    stage_type: ThermalStage
    temperature_C: float | None
    temperature_range: tuple[float, float] | None = None
    time_h: float | None = None
    act_token: str = ""
    subject: str = ""
    provenance_path: str = ""
    is_synthesis_eligible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_type": self.stage_type.value,
            "temperature_C": self.temperature_C,
            "temperature_range": list(self.temperature_range) if self.temperature_range else None,
            "time_h": self.time_h,
            "act_token": self.act_token,
            "subject": self.subject,
            "provenance_path": self.provenance_path,
            "is_synthesis_eligible": self.is_synthesis_eligible,
        }


@dataclass
class BenchmarkProvenanceRecord:
    """Full provenance record for a benchmark query target."""
    qid: str
    record_id: str
    raw_id: str | int
    source_dataset: str
    doi: str
    target: str
    target_raw: str
    family: str
    chemsys: str
    literature_precursors: list[str]
    synthesis_method: SynthesisMethod
    eligibility_status: BenchmarkEligibility
    publisher_title: str | None = None
    publisher_journal: str | None = None
    publisher_year: int | None = None
    precursor_evidence_type: str = "unknown"
    balanced_reaction: str | None = None
    thermal_stages: list[AttributedThermalStage] = field(default_factory=list)
    primary_synthesis_T_C: float | None = None
    primary_stage_name: str | None = None
    conditions_scope: str = "unknown"  # "reaction" | "paper" | "unknown"
    source_evidence_snippet: str | None = None
    eligibility_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "record_id": self.record_id,
            "raw_id": self.raw_id,
            "source_dataset": self.source_dataset,
            "doi": self.doi,
            "publisher_title": self.publisher_title or "UNKNOWN",
            "publisher_journal": self.publisher_journal or "UNKNOWN",
            "publisher_year": self.publisher_year,
            "target": self.target,
            "target_raw": self.target_raw,
            "family": self.family,
            "chemsys": self.chemsys,
            "literature_precursors": self.literature_precursors,
            "precursor_evidence_type": self.precursor_evidence_type,
            "balanced_reaction": self.balanced_reaction,
            "synthesis_method": self.synthesis_method.value,
            "thermal_stages": [s.to_dict() for s in self.thermal_stages],
            "primary_synthesis_T_C": self.primary_synthesis_T_C,
            "primary_stage_name": self.primary_stage_name,
            "conditions_scope": self.conditions_scope,
            "source_evidence_snippet": self.source_evidence_snippet,
            "eligibility_status": self.eligibility_status.value,
            "eligibility_reasons": self.eligibility_reasons,
        }

