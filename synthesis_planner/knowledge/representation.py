"""Structured Knowledge Representation for Physics-Based Synthesis Reasoning.

Defines the core knowledge structures connecting:
1. Material identity, physical state, and polymorph.
2. Oxidation states and redox environments.
3. Precursor decomposition, formation, and intermediate reactions.
4. Gas evolution and atmosphere-dependent equilibria.
5. Competing phases and reaction selectivity.
6. Volatility and containment behavior.
7. Reaction kinetics, particle size, and diffusion limitations.
8. Synthesis objectives and processing-stage requirements.
9. Classification of reasoning claims (Hypothesis, Evidence, Calculation, Assumption, Unknown).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class EvidenceStatus(str, Enum):
    ESTABLISHED = "ESTABLISHED"          # Formally measured in peer-reviewed reference / tabulated database
    PHYSICAL_BOUND = "PHYSICAL_BOUND"    # Derived from first principles or rigorous physical inequality
    HYPOTHESIS = "HYPOTHESIS"            # Plausible chemical mechanism proposing further verification
    CONTRADICTED = "CONTRADICTED"        # Proven unfeasible under specified physical conditions


class KnowledgeProvenance(str, Enum):
    NASA_CEA = "NASA_CEA"
    NIST_JANAF = "NIST_JANAF"
    MATERIALS_PROJECT = "MATERIALS_PROJECT"
    BARIN_THERMOCHEMISTRY = "BARIN_THERMOCHEMISTRY"
    LITERATURE_EXPERIMENTAL = "LITERATURE_EXPERIMENTAL"
    PHYSICAL_LAW = "PHYSICAL_LAW"
    LLM_REASONING = "LLM_REASONING"
    HEURISTIC_ESTIMATE = "HEURISTIC_ESTIMATE"
    UNKNOWN = "UNKNOWN"


class ClaimKind(str, Enum):
    """Rigorous classification of every scientific claim in reasoning."""
    MODEL_PREDICTION = "MODEL_PREDICTION"
    MECHANISM_HYPOTHESIS = "MECHANISM_HYPOTHESIS"
    LLM_HYPOTHESIS = "LLM_HYPOTHESIS"
    LITERATURE_EVIDENCE = "LITERATURE_EVIDENCE"
    NUMERICAL_PHYSICS_CALCULATION = "NUMERICAL_PHYSICS_CALCULATION"
    ASSUMPTION = "ASSUMPTION"
    UNVALIDATED_ASSUMPTION = "UNVALIDATED_ASSUMPTION"
    UNKNOWN_PHYSICAL_INFORMATION = "UNKNOWN_PHYSICAL_INFORMATION"


EvidenceType = ClaimKind


@dataclass
class TypedEvidenceClaim:
    """A scientific claim with explicit chemical identity, phases, conditions, provenance, and validation."""
    material_or_reaction: str                     # e.g. "BaCO3(cond) + TiO2(cond) -> BaTiO3(cond) + CO2(g)"
    species_and_phases: Dict[str, str]           # {"BaCO3": "condensed", "TiO2": "condensed", "BaTiO3": "condensed", "CO2": "gas"}
    environmental_applicability: Dict[str, Any]  # {"T_C": 950.0, "total_pressure_bar": 1.0, "atmosphere": "air", "containment": "open_flow"}
    claimed_mechanism: str                       # e.g. "Direct solid-state coreaction with CO2 evolution"
    evidence_type: EvidenceType                  # Validated EvidenceType enum
    numerical_property: Optional[float] = None   # e.g. -25.4
    units: Optional[str] = None                  # e.g. "kJ/mol target"
    normalization: Optional[str] = None          # "per_mol_target", "per_mol_atoms", "bar", "°C"
    citation_or_database_id: Optional[str] = None # e.g. "NIST_JANAF", "10.1016/j.materresbull.2018.02.015", "NASA_CEA_9coeff"
    assumptions: List[str] = field(default_factory=list)
    uncertainty_description: Optional[str] = None

    def __post_init__(self) -> None:
        self.validate_provenance()

    def validate_provenance(self) -> None:
        """Enforces that claims cannot falsely claim literature or calculation provenance."""
        if self.evidence_type == EvidenceType.LITERATURE_EVIDENCE:
            if not self.citation_or_database_id or not any(
                p in self.citation_or_database_id.lower()
                for p in ("10.", "doi:", "bib_", "et al", "handbook", "table")
            ):
                raise ValueError(
                    f"Invalid claim classification: LITERATURE_EVIDENCE requires a verified DOI or literature citation, "
                    f"got: {self.citation_or_database_id!r}"
                )
        elif self.evidence_type == EvidenceType.NUMERICAL_PHYSICS_CALCULATION:
            if self.numerical_property is None or not self.citation_or_database_id:
                raise ValueError(
                    f"Invalid claim classification: NUMERICAL_PHYSICS_CALCULATION requires a verified numerical property "
                    f"and database identifier, got value={self.numerical_property}, db={self.citation_or_database_id!r}"
                )
        elif self.evidence_type == EvidenceType.UNKNOWN_PHYSICAL_INFORMATION:
            if not self.uncertainty_description:
                raise ValueError(
                    f"Invalid claim classification: UNKNOWN_PHYSICAL_INFORMATION requires an uncertainty_description, "
                    f"got: {self.uncertainty_description!r}"
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "material_or_reaction": self.material_or_reaction,
            "species_and_phases": self.species_and_phases,
            "environmental_applicability": self.environmental_applicability,
            "claimed_mechanism": self.claimed_mechanism,
            "evidence_type": self.evidence_type.value,
            "numerical_property": self.numerical_property,
            "units": self.units,
            "normalization": self.normalization,
            "citation_or_database_id": self.citation_or_database_id,
            "assumptions": self.assumptions,
            "uncertainty_description": self.uncertainty_description,
        }


@dataclass
class ClassifiedClaim:
    """A claim tagged with its exact epistemic category (backward-compatible view)."""
    claim_kind: ClaimKind
    statement: str
    source_reference: Optional[str] = None
    numerical_value: Optional[float] = None
    units: Optional[str] = None


@dataclass
class ClassifiedReasoningDossier:
    """Comprehensive evidence dossier separating hypotheses from measurements and model outputs."""
    model_predictions: List[str] = field(default_factory=list)
    mechanism_hypotheses: List[str] = field(default_factory=list)
    llm_hypotheses: List[str] = field(default_factory=list)
    literature_evidence: List[str] = field(default_factory=list)
    numerical_physics_calculations: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    unknown_physical_information: List[str] = field(default_factory=list)
    typed_claims: List[TypedEvidenceClaim] = field(default_factory=list)

    def add_claim(self, claim: TypedEvidenceClaim) -> None:
        claim.validate_provenance()
        self.typed_claims.append(claim)
        stmt = f"{claim.material_or_reaction}: {claim.claimed_mechanism}"
        if claim.numerical_property is not None and claim.units:
            stmt += f" ({claim.numerical_property} {claim.units})"
        if claim.citation_or_database_id:
            stmt += f" [{claim.citation_or_database_id}]"

        if claim.evidence_type == EvidenceType.MODEL_PREDICTION:
            self.model_predictions.append(stmt)
        elif claim.evidence_type in (EvidenceType.MECHANISM_HYPOTHESIS, EvidenceType.LLM_HYPOTHESIS):
            self.mechanism_hypotheses.append(stmt)
            self.llm_hypotheses.append(stmt)
        elif claim.evidence_type == EvidenceType.LITERATURE_EVIDENCE:
            self.literature_evidence.append(stmt)
        elif claim.evidence_type == EvidenceType.NUMERICAL_PHYSICS_CALCULATION:
            self.numerical_physics_calculations.append(stmt)
        elif claim.evidence_type in (EvidenceType.ASSUMPTION, EvidenceType.UNVALIDATED_ASSUMPTION):
            self.assumptions.append(stmt)
        elif claim.evidence_type == EvidenceType.UNKNOWN_PHYSICAL_INFORMATION:
            self.unknown_physical_information.append(stmt)

    @property
    def typed_claims_count(self) -> int:
        return len(self.typed_claims)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_predictions": self.model_predictions,
            "mechanism_hypotheses": self.mechanism_hypotheses,
            "llm_hypotheses": self.llm_hypotheses,
            "literature_evidence": self.literature_evidence,
            "numerical_physics_calculations": self.numerical_physics_calculations,
            "assumptions": self.assumptions,
            "unknown_physical_information": self.unknown_physical_information,
            "typed_claims_count": len(self.typed_claims),
            "typed_claims": [c.to_dict() for c in self.typed_claims],
        }


@dataclass
class KnowledgeClaim:
    """An atomic physical or chemical claim with explicit provenance and applicability boundaries."""
    subject: str                                 # e.g. "BaCO3", "VO2", "Se"
    predicate: str                               # e.g. "decomposes_at", "oxidizes_to", "vapor_pressure"
    value: Any                                   # Numerical value or structured relationship
    units: Optional[str] = None                  # e.g. "kJ/mol", "bar", "°C", "m^2/s"
    conditions: Dict[str, Any] = field(default_factory=dict) # e.g. {"T_C": 800, "pO2_bar": 0.21}
    applicability_limits: Dict[str, Any] = field(default_factory=dict) # e.g. {"T_min_C": 25, "T_max_C": 1200}
    provenance: KnowledgeProvenance = KnowledgeProvenance.PHYSICAL_LAW
    evidence_status: EvidenceStatus = EvidenceStatus.ESTABLISHED
    source_reference: Optional[str] = None
    confidence: float = 1.0


@dataclass
class MaterialIdentity:
    """Crystallographic and physical identity of a solid chemical species."""
    formula: str
    standard_name: str
    crystal_system: Optional[str] = None         # "cubic", "tetragonal", "monoclinic", "hexagonal", etc.
    space_group: Optional[str] = None
    polymorph_name: Optional[str] = None         # "rutile", "anatase", "perovskite_cubic", "M1_monoclinic"
    melting_point_C: Optional[float] = None
    decomposition_point_C: Optional[float] = None
    tammann_temperature_C: Optional[float] = None # ~0.5 * (T_melt_K) - 273.15
    formation_energy_per_atom_eV: Optional[float] = None # from Materials Project
    energy_above_hull_eV_atom: Optional[float] = 0.0
    known_oxidation_states: Dict[str, int] = field(default_factory=dict)
    provenance: KnowledgeProvenance = KnowledgeProvenance.MATERIALS_PROJECT


@dataclass
class RedoxProfile:
    """Redox stability envelope for elements and multivalent compounds."""
    element: str
    stable_oxidation_states: List[int]
    target_oxidation_state: int
    po2_stability_range_bar: Tuple[float, float] = (1e-30, 1.0) # (min_pO2, max_pO2) at reference T
    oxidizing_product: Optional[str] = None      # higher-valent oxide formed in air
    reducing_product: Optional[str] = None       # lower-valent suboxide formed in vacuum/reducing
    reference_temperature_C: float = 600.0
    oxidation_free_energy_kJ_mol: Optional[float] = None # delta_G of oxidation at ref T
    provenance: KnowledgeProvenance = KnowledgeProvenance.NIST_JANAF


@dataclass
class PrecursorDecomposition:
    """Thermal decomposition pathway of an initial precursor salt."""
    precursor_formula: str
    decomposition_reaction: str                  # e.g. "BaCO3 -> BaO + CO2"
    solid_product: str                           # e.g. "BaO"
    gaseous_byproducts: List[str]                # e.g. ["CO2"]
    onset_temperature_C: float                   # temperature where decomposition begins
    equilibrium_temperature_C: float             # temperature where p_gas reaches 1.0 bar
    mass_loss_percent: float                     # stoichiometric gas mass evolved
    requires_loose_calcination: bool = True      # True if solid outgassing can rupture compacted pellets
    provenance: KnowledgeProvenance = KnowledgeProvenance.BARIN_THERMOCHEMISTRY


@dataclass
class VolatilityProfile:
    """Vapor pressure and volatility envelope for elements and high-vapor-pressure compounds."""
    species_formula: str
    normal_boiling_point_C: Optional[float] = None
    sublimation_point_C: Optional[float] = None
    vapor_pressure_at_target_T_bar: float = 0.0
    critical_containment_required: str = "open_flow" # "open_flow", "sealed_ampoule", "inert_overpressure"
    volatilization_hazard: str = "none"          # "none", "stoichiometry_loss", "ampoule_overpressure_burst"
    provenance: KnowledgeProvenance = KnowledgeProvenance.NASA_CEA


@dataclass
class AmpoulePressureAssessment:
    """Assessment of internal vapor pressure inside a sealed quartz ampoule."""
    peak_temperature_C: float
    ampoule_volume_cm3: float
    total_vapor_moles: float
    calculated_pressure_bar: float
    maximum_allowable_pressure_bar: float = 12.0 # Standard heavy-wall quartz safety ceiling
    is_pressure_safe: bool = True
    rupture_hazard: str = "safe"                 # "safe", "moderate_risk", "critical_burst_hazard"
    recommended_mitigation: str = ""


@dataclass
class KineticProfile:
    """Solid-state diffusion and reaction transport characteristics."""
    reaction_pair: Tuple[str, str]               # (Reactant A, Reactant B), e.g. ("MgO", "Al2O3")
    product: str                                 # "MgAl2O4"
    D0_m2_s: Optional[float] = None              # Arrhenius pre-factor
    Ea_kJ_mol: Optional[float] = None            # Activation energy
    rate_controlling_species: Optional[str] = None # slow-diffusing cation
    predicted_conversion_12h_500C: float = 0.0
    predicted_conversion_12h_1400C: float = 1.0
    provenance: KnowledgeProvenance = KnowledgeProvenance.PHYSICAL_LAW


@dataclass
class CompetingPhases:
    """Competing binary or ternary phases along the target phase diagram."""
    target_formula: str
    competing_formulas: List[str]                # e.g. ["Ba2TiO4", "BaTi2O5"] for BaTiO3
    formation_driving_force_preference: str = "target_dominant" # "target_dominant", "intermediate_kinetics"
    provenance: KnowledgeProvenance = KnowledgeProvenance.MATERIALS_PROJECT
