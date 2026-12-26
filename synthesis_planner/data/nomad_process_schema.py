"""NOMAD Material Processing Unified Process Schema.

Establishes a common, FAIRmat-NFDI `nomad-material-processing` aligned representation
before merging heterogeneous experimental and literature synthesis datasets:
  - Solid-state ceramic synthesis (bulk_solid_state, calcination, sintering)
  - Physical Vapor Deposition (PLD, sputtering, MBE, thermal evaporation)
  - Chemical Vapor Deposition & ALD (ALD, CVD, MOCVD)
  - Solution processing (sol-gel, hydrothermal, precipitation)
  - Combinatorial libraries (HTEM) & failed/unsuccessful growth tracking (2DCC LiST)
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class NOMADMethodFamily(str, Enum):
    BULK_SOLID_STATE = "bulk_solid_state"
    PULSED_LASER_DEPOSITION = "pulsed_laser_deposition"
    SPUTTER_DEPOSITION = "sputter_deposition"
    MOLECULAR_BEAM_EPITAXY = "molecular_beam_epitaxy"
    ATOMIC_LAYER_DEPOSITION = "atomic_layer_deposition"
    CHEMICAL_VAPOR_DEPOSITION = "chemical_vapor_deposition"
    SOLUTION_PREPARATION = "solution_preparation"
    MELT_OR_FLUX_GROWTH = "melt_or_flux_growth"
    PHYSICAL_VAPOR_DEPOSITION_OTHER = "physical_vapor_deposition_other"


class NOMADSynthesisOutcome(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    REPORTED_LITERATURE = "reported_literature"
    UNKNOWN = "unknown"


class NOMADPrecursorSpec(BaseModel):
    """Maps to NOMAD PureSubstanceComponent / PVDSource / PLDSource / SolutionComponent."""
    formula_or_name: str
    role: str = "reactant"  # "reactant", "sputter_target", "pld_target", "effusion_cell", "co_reactant", "carrier_gas"
    power_W: Optional[float] = None
    flux_atoms_cm2_s: Optional[float] = None
    volatility_notes: Optional[str] = None
    safety_notes: Optional[str] = None


class NOMADSubstrateSpec(BaseModel):
    """Maps to NOMAD CrystallineSubstrate."""
    material: Optional[str] = None
    orientation_hkl: Optional[str] = None
    miscut_deg: Optional[float] = None
    substrate_temperature_C: Optional[float] = None


class NOMADChamberEnvironment(BaseModel):
    """Maps to NOMAD ChamberEnvironment (gas_flow, pressure, heater)."""
    gases: List[str] = Field(default_factory=list)
    gas_flow_sccm: List[float] = Field(default_factory=list)
    base_pressure_mtorr: Optional[float] = None
    growth_pressure_mtorr: Optional[float] = None
    pressure_range_raw: Optional[str] = None
    atmosphere_kind: str = "unspecified"
    containment_kind: str = "unspecified"


class NOMADProcessStep(BaseModel):
    """Maps to NOMAD VaporDepositionStep / PLDStep / AnnealingStep / Calcination."""
    step_index: int = 0
    step_name: str
    step_kind: str  # "deposition", "calcination", "synthesis_reaction", "annealing", "cooling", "pre_reaction_soak"
    temperature_C: Optional[float] = None
    temperature_range_raw: Optional[str] = None
    duration_min: Optional[float] = None
    cycles_or_pulses: Optional[int] = None
    laser_energy_mJ: Optional[float] = None
    laser_rep_rate_Hz: Optional[float] = None
    laser_wavelength_nm: Optional[float] = None
    target_substrate_distance_cm: Optional[float] = None
    cooling_rate_C_min: Optional[float] = None


class NOMADOutcomeSpec(BaseModel):
    """Maps to NOMAD ThinFilm / ElectronicProperties / Characterization coverage."""
    has_xrd: bool = False
    has_xrf: bool = False
    has_rheed: bool = False
    has_optical: bool = False
    has_electrical: bool = False
    has_sem_tem_afm: bool = False
    growth_per_cycle_A: Optional[float] = None
    thickness_nm: Optional[float] = None
    rms_roughness_A: Optional[float] = None
    quality_score: Optional[float] = None
    synthesis_outcome: NOMADSynthesisOutcome = NOMADSynthesisOutcome.UNKNOWN
    failure_notes: Optional[str] = None


class NOMADSynthesisProcess(BaseModel):
    """Unified NOMAD-compatible synthesis process entry."""
    process_id: str
    source_database: str  # "HTEM", "PARADIM", "AtomicLimits_ALD", "SolidState_Records", "PLD_BERT", "2DCC_LiST"
    source_identifier: str
    source_doi_or_url: Optional[str] = None

    method_family: NOMADMethodFamily
    target_material: str
    target_elements: List[str] = Field(default_factory=list)
    product_form: str = "thin_film"  # "thin_film", "bulk_powder", "single_crystal", "2d_layer"

    precursors: List[NOMADPrecursorSpec] = Field(default_factory=list)
    substrate: Optional[NOMADSubstrateSpec] = None
    environment: NOMADChamberEnvironment = Field(default_factory=NOMADChamberEnvironment)
    steps: List[NOMADProcessStep] = Field(default_factory=list)
    outcome: NOMADOutcomeSpec = Field(default_factory=NOMADOutcomeSpec)

    is_combinatorial_library: bool = False
    n_library_samples: Optional[int] = None
    notes: Optional[str] = None

    def to_flat_record(self) -> Dict[str, Any]:
        """Serialize to a flat dictionary suitable for unified Parquet storage."""
        primary_T = None
        primary_dur = None
        for st in self.steps:
            if st.step_kind in ("deposition", "synthesis_reaction", "sintering") and st.temperature_C is not None:
                primary_T = st.temperature_C
                primary_dur = st.duration_min
                break
        if primary_T is None and self.substrate and self.substrate.substrate_temperature_C is not None:
            primary_T = self.substrate.substrate_temperature_C
        if primary_T is None and self.steps:
            temps = [s.temperature_C for s in self.steps if s.temperature_C is not None]
            primary_T = max(temps) if temps else None

        return {
            "process_id": self.process_id,
            "source_database": self.source_database,
            "source_identifier": self.source_identifier,
            "source_doi_or_url": self.source_doi_or_url,
            "method_family": self.method_family.value,
            "target_material": self.target_material,
            "target_elements": self.target_elements,
            "product_form": self.product_form,
            "precursor_names": [p.formula_or_name for p in self.precursors],
            "substrate_material": self.substrate.material if self.substrate else None,
            "primary_temperature_C": primary_T,
            "primary_duration_min": primary_dur,
            "base_pressure_mtorr": self.environment.base_pressure_mtorr,
            "growth_pressure_mtorr": self.environment.growth_pressure_mtorr,
            "gases": self.environment.gases,
            "atmosphere_kind": self.environment.atmosphere_kind,
            "containment_kind": self.environment.containment_kind,
            "n_steps": len(self.steps),
            "steps_json": json.dumps([s.model_dump() for s in self.steps]),
            "has_xrd": self.outcome.has_xrd,
            "has_xrf": self.outcome.has_xrf,
            "has_rheed": self.outcome.has_rheed,
            "has_optical": self.outcome.has_optical,
            "has_electrical": self.outcome.has_electrical,
            "growth_per_cycle_A": self.outcome.growth_per_cycle_A,
            "quality_score": self.outcome.quality_score,
            "synthesis_outcome": self.outcome.synthesis_outcome.value,
            "is_combinatorial_library": self.is_combinatorial_library,
            "n_library_samples": self.n_library_samples,
            "notes": self.notes,
        }
