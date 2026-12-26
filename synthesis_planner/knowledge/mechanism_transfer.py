"""Mechanism-Aware Literature Transfer for Novel Materials Synthesis.

Implements:
1. Structured Reaction-Mechanism Knowledge Base:
   Records exact precursors, conditions, decomposition steps, intermediate phases,
   competing pathways, transport limits, and observation modalities (directly observed,
   inferred experimentally, proposed theoretically).
2. Chemically Intelligent Analog Retrieval:
   Retrieves related experimental systems based on shared elemental chemistry,
   cation valence, coordination/structural family, anion chemistry, and precursor type.
   Strict leakage prevention: excludes direct target records when evaluating novel transfer.
3. Mechanism Transferability Evaluator:
   Physically evaluates transferability (SUPPORTED, PLAUSIBLE, REQUIRES_ADAPTATION,
   INCOMPATIBLE, UNRESOLVED) across redox, thermodynamics, volatility, and Tammann scaling.
4. Selectable Planning Modes:
   - MODE_A_PHYSICS_ONLY: ML + physics without literature retrieval.
   - MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER: Cross-material analog transfer for novel targets.
   - MODE_C_LITERATURE_ASSISTED_REPRODUCTION: Exact-target literature adaptation.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from synthesis_planner.chem.formula import (
    chemical_family,
    parse_formula,
    try_parse,
)
from pymatgen.core import Composition, Element
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.physics.kinetics.melting_points import get_precursor_melting_point_K
from synthesis_planner.physics.thermodynamics.mp_client import MPClient

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Enums
# -----------------------------------------------------------------------------

class ObservationModality(str, Enum):
    """How the reaction mechanism was established in the cited source."""
    DIRECTLY_OBSERVED = "DIRECTLY_OBSERVED"        # In situ HT-XRD, TGA-DSC, environmental TEM, in situ spectroscopy
    INFERRED_EXPERIMENTALLY = "INFERRED_EXPERIMENTALLY"  # Ex situ quench XRD, phase titration, EDX mapping
    PROPOSED_THEORETICALLY = "PROPOSED_THEORETICALLY"    # DFT pathway calculation, CALPHAD thermodynamic modeling


class TransferabilityVerdict(str, Enum):
    """Physical assessment of whether an experimental mechanism applies to a novel target."""
    TRANSFER_SUPPORTED_BY_EVIDENCE = "TRANSFER_SUPPORTED_BY_EVIDENCE"
    TRANSFER_PHYSICALLY_PLAUSIBLE = "TRANSFER_PHYSICALLY_PLAUSIBLE"
    TRANSFER_REQUIRES_ADAPTATION = "TRANSFER_REQUIRES_ADAPTATION"
    TRANSFER_PHYSICALLY_INCOMPATIBLE = "TRANSFER_PHYSICALLY_INCOMPATIBLE"
    TRANSFER_UNRESOLVED = "TRANSFER_UNRESOLVED"


class PlanningMode(str, Enum):
    """User-selectable planning mode separating independent prediction from reproduction."""
    MODE_A_PHYSICS_ONLY = "MODE_A_PHYSICS_ONLY"
    MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER = "MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER"
    MODE_C_LITERATURE_ASSISTED_REPRODUCTION = "MODE_C_LITERATURE_ASSISTED_REPRODUCTION"


# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------

@dataclass
class ReactionMechanismRecord:
    """A verified, structured record of an experimentally established synthesis mechanism."""
    mechanism_id: str
    source_material: str
    source_doi: str
    source_citation: str
    crystal_structure_family: str       # "perovskite_ABO3", "chalcopyrite_ABC2", "spinel_AB2O4", "kesterite_A2BCX4", "scheelite", "delafossite"
    anion_chemistry: str                # "oxide", "sulfide", "selenide", "pnictide", "halide"
    precursors: List[str]
    precursor_classes: List[str]        # "alkaline_earth_carbonate", "transition_metal_oxide", "binary_sulfide", "metal_acetate", etc.
    product_form: str                   # "powder", "dense_pellet", "thin_film", "single_crystal"
    synthesis_method: str               # "conventional_solid_state", "thin_film_deposition", "sol_gel", etc.
    reaction_environment: Dict[str, Any] # {"atmosphere": "air", "containment": "open_flow", "primary_T_C": 950.0}
    observed_decompositions: List[str]
    observed_intermediate_phases: List[str]
    competing_pathways: List[str]
    rate_limiting_step: str
    transport_limitations: str
    evidence_measurements: List[str]    # ["in-situ HT-XRD", "TGA-DSC"]
    observation_modality: ObservationModality
    source_evidence_snippet: str
    author_interpretation: str
    transferability_rules: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["observation_modality"] = self.observation_modality.value
        return d


@dataclass
class MechanismTransferEvaluation:
    """Full physics-based evaluation of a transferred reaction mechanism for a target material."""
    target_formula: str
    mechanism_id: str
    source_material: str
    source_doi: str
    verdict: TransferabilityVerdict
    shared_chemical_features: List[str]
    chemical_and_physical_differences: Dict[str, Any]
    recommended_temperature_adjustment_C: Optional[float] = None
    recommended_target_temperature_C: Optional[float] = None
    recommended_atmosphere_adjustment: Optional[str] = None
    recommended_intermediate_hypotheses: List[str] = field(default_factory=list)
    potential_competing_sinks: List[str] = field(default_factory=list)
    risk_factors: List[str] = field(default_factory=list)
    justification: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


class AnalogRetrievalMatch:
    """Chemically intelligent analog retrieval match object.
    Supports attribute access (.mechanism, .score, .match_rationale),
    dictionary indexing (['mechanism'], ['score'], ['match_rationale']),
    tuple indexing ([0], [1], [2]),
    and tuple unpacking (for rec, score, rationale in matches: ...).
    """
    def __init__(self, mechanism: ReactionMechanismRecord, score: float, match_rationale: Dict[str, Any]):
        self.mechanism = mechanism
        self.score = score
        self.match_rationale = match_rationale

    def __getitem__(self, key: Union[int, str]):
        if isinstance(key, int):
            if key == 0:
                return self.mechanism
            elif key == 1:
                return self.score
            elif key == 2:
                return self.match_rationale
            raise IndexError("AnalogRetrievalMatch index out of range")
        elif isinstance(key, str):
            if key == "mechanism":
                return self.mechanism
            elif key in ("score", "applicability_score"):
                return self.score
            elif key in ("match_rationale", "rationale"):
                return self.match_rationale
            raise KeyError(f"Invalid key {key} for AnalogRetrievalMatch")
        raise TypeError(f"Invalid index type {type(key)}")

    def __iter__(self):
        return iter((self.mechanism, self.score, self.match_rationale))

    def __len__(self):
        return 3

    def get(self, key: str, default: Any = None):
        try:
            return self[key]
        except KeyError:
            return default


# -----------------------------------------------------------------------------
# Curated Mechanism Knowledge Base
# -----------------------------------------------------------------------------

_RAW_CURATED_MECHANISMS: List[ReactionMechanismRecord] = [
    # 1. BaTiO3 Perovskite Decarbonation & Counter-Diffusion
    ReactionMechanismRecord(
        mechanism_id="MECH_BATIO3_PEROVSKITE_SOLID_STATE",
        source_material="BaTiO3",
        source_doi="10.1111/j.1151-2916.1979.tb19077.x",
        source_citation="H. Nishiyama et al., J. Am. Ceram. Soc. 62, 538 (1979)",
        crystal_structure_family="perovskite_ABO3",
        anion_chemistry="oxide",
        precursors=["BaCO3", "TiO2"],
        precursor_classes=["alkaline_earth_carbonate", "transition_metal_oxide"],
        product_form="powder",
        synthesis_method="conventional_solid_state",
        reaction_environment={"atmosphere": "air", "containment": "open_flow", "primary_T_C": 1200.0},
        observed_decompositions=["BaCO3 -> BaO + CO2 (accelerated at TiO2 phase boundary starting at 800 °C)"],
        observed_intermediate_phases=["Ba2TiO4 (orthorhombic)", "BaTi2O5"],
        competing_pathways=["Ba2TiO4 formation at low temperatures consumes local Ba excess"],
        rate_limiting_step="Ba2+ and O2- interdiffusion across the continuous BaTiO3 product layer into TiO2 core",
        transport_limitations="Slow cation diffusion requires high temperature (>1100 °C) or fine milling (sub-micron)",
        evidence_measurements=["in situ HT-XRD", "TGA-DSC mass-loss curves", "SEM marker experiments"],
        observation_modality=ObservationModality.DIRECTLY_OBSERVED,
        source_evidence_snippet="HT-XRD diffractograms show initial appearance of Ba2TiO4 at 810 °C, which subsequently converts into perovskite BaTiO3 above 1050 °C as Ba diffuses into residual TiO2.",
        author_interpretation="The reaction is governed by Wagner counter-diffusion; Ba2TiO4 forms as a transient kinetic intermediate due to fast surface wetting by decomposing barium carbonate.",
        transferability_rules=[
            "Transfers to A(2+)B(4+)O3 perovskites (e.g. SrTiO3, CaZrO3, BaSnO3, Sr2FeMoO6)",
            "A-site carbonate decarbonates at lower temperature when in intimate contact with acidic B-site oxide",
            "Transient A2BO4 orthotitanate/orthozirconate phase forms prior to perovskite completion",
        ],
    ),
    # 2. SrTiO3 / Sr-Molybdate Controlled Atmosphere Coreaction
    ReactionMechanismRecord(
        mechanism_id="MECH_SRMOO4_PEROVSKITE_REDUCTION",
        source_material="SrMoO4",
        source_doi="10.1016/0022-4596(72)90184-7",
        source_citation="L. H. Brixner et al., J. Solid State Chem. 5, 247 (1972)",
        crystal_structure_family="scheelite",
        anion_chemistry="oxide",
        precursors=["SrCO3", "MoO3"],
        precursor_classes=["alkaline_earth_carbonate", "refractory_metal_oxide"],
        product_form="powder",
        synthesis_method="conventional_solid_state",
        reaction_environment={"atmosphere": "reducing_H2_Ar", "containment": "open_flow", "primary_T_C": 1100.0},
        observed_decompositions=["MoO3 sublimation above 750 °C if unreacted; controlled by rapid coreaction with SrCO3"],
        observed_intermediate_phases=["SrMoO4 (scheelite)", "Sr3MoO6"],
        competing_pathways=["Over-reduction to metallic Mo or MoO2 if pO2 is too low; oxidation to SrMoO4 if pO2 is too high"],
        rate_limiting_step="Reduction of Mo(6+) to Mo(5+) under 5% H2/Ar with simultaneous oxygen vacancy ordering",
        transport_limitations="Requires flowing forming gas (5% H2 / 95% Ar) to establish pO2 ~ 10^-14 bar at 1100 °C",
        evidence_measurements=["thermogravimetric reduction curves", "powder XRD Rietveld refinement"],
        observation_modality=ObservationModality.DIRECTLY_OBSERVED,
        source_evidence_snippet="Pure SrMoO4 was formed at 800 °C in air, then reduced under 5% H2/Ar at 1100 °C to yield valence-controlled reduced perovskites with ordered B-sites.",
        author_interpretation="Mo(6+) must be stabilized as a solid intermediate (SrMoO4) before high-temperature reduction to avoid volatile MoO3 loss.",
        transferability_rules=[
            "Transfers to double perovskites containing molybdenum (e.g. Sr2FeMoO6, Ba2FeMoO6)",
            "Requires two-stage processing: initial coreaction to trap volatile MoO3 as molybdate, followed by controlled reduction",
            "Atmosphere must be strictly controlled (H2/Ar or CO/CO2) to stabilize intermediate oxidation states without metallic precipitation",
        ],
    ),
    # 3. CuInS2 Chalcopyrite Sealed Ampoule Elemental Synthesis
    ReactionMechanismRecord(
        mechanism_id="MECH_CUINS2_CHALCOPYRITE_SEALED",
        source_material="CuInS2",
        source_doi="10.1002/crat.201300229",
        source_citation="S. Mehdaoui et al., Cryst. Res. Technol. 48, 229 (2013)",
        crystal_structure_family="chalcopyrite_ABC2",
        anion_chemistry="sulfide",
        precursors=["Cu", "In", "S"],
        precursor_classes=["elemental_metal", "elemental_chalcogen"],
        product_form="powder",
        synthesis_method="conventional_solid_state",
        reaction_environment={"atmosphere": "vacuum", "containment": "sealed_ampoule", "primary_T_C": 1120.0},
        observed_decompositions=["Elemental S vaporization generating internal vapor pressure up to 25 bar if heated rapidly"],
        observed_intermediate_phases=["CuIn5S8 (spinel intermediate)", "Cu2S", "In2S3"],
        competing_pathways=["CuIn5S8 persists if sulfur vapor is lost or if temperature is below 850 °C"],
        rate_limiting_step="Dissolution and conversion of CuIn5S8 spinel phase into stoichiometric chalcopyrite CuInS2",
        transport_limitations="Vapor-phase sulfur transport across ampoule; burst hazard requires slow multi-stage heating profile",
        evidence_measurements=["sealed tube thermal profiling", "ex situ XRD of temperature-quenched runs", "SEM-EDX"],
        observation_modality=ObservationModality.INFERRED_EXPERIMENTALLY,
        source_evidence_snippet="Pre-heating at 400 °C for 24 h was mandatory to pre-react sulfur with copper and indium before ramping to 1120 °C, eliminating explosion risk.",
        author_interpretation="Low-temperature pre-soak forms binary sulfides (Cu2S, In2S3) and consumes free sulfur, bounding internal pressure before high-temperature chalcopyrite homogenization.",
        transferability_rules=[
            "Transfers to I-III-VI2 chalcopyrites (e.g. CuGaS2, AgInS2, CuAlS2, CuInSe2, CuGaSe2)",
            "Elemental chalcogen routes require a two-stage thermal schedule: pre-reaction at 350-450 °C, then high-T soak",
            "Spinel intermediate (AB5X8) commonly forms as a kinetic intermediate before stoichiometric ABC2 ordering",
        ],
    ),
    # 4. NaNbO3 Alkaline Niobate Sintering with Alkali Volatility Mitigation
    ReactionMechanismRecord(
        mechanism_id="MECH_NANBO3_ALKALINE_NIOBATE_SINTERING",
        source_material="NaNbO3",
        source_doi="10.1016/j.jeurceramsoc.2014.01.035",
        source_citation="J. Koruza & B. Malič, J. Eur. Ceram. Soc. 34, 1955 (2014)",
        crystal_structure_family="perovskite_ABO3",
        anion_chemistry="oxide",
        precursors=["Na2CO3", "Nb2O5"],
        precursor_classes=["alkali_carbonate", "refractory_metal_oxide"],
        product_form="dense_pellet",
        synthesis_method="conventional_solid_state",
        reaction_environment={"atmosphere": "air", "containment": "closed_crucible_sacrificial_bed", "primary_T_C": 1260.0},
        observed_decompositions=["Na2O volatilization from green body above 950 °C (p_Na2O > 10^-4 bar at 1200 °C)"],
        observed_intermediate_phases=["Na2Nb4O11", "Na3NbO4 (surface layer)"],
        competing_pathways=["Na deficiency produces niobium-rich secondary phases (Na2Nb4O11) and arrests densification"],
        rate_limiting_step="Initial-stage sintering governed by oxygen vacancy grain-boundary diffusion in dense compact",
        transport_limitations="Alkali loss creates stoichiometric gradient; requires protective local vapor atmosphere",
        evidence_measurements=["high-temperature dilatometry", "TGA Knudsen effusion mass-loss", "XRD Rietveld"],
        observation_modality=ObservationModality.DIRECTLY_OBSERVED,
        source_evidence_snippet="Dilatometry demonstrates rapid shrinkage between 1100 and 1240 °C. Embedding pellets in sacrificial NaNbO3 + 5 mol% Na2CO3 powder bed inside closed alumina crucible maintained 96% theoretical density.",
        author_interpretation="The sacrificial powder bed creates an equilibrium Na2O partial pressure in the micro-environment, suppressing outward alkali diffusion from the sintering ceramic body.",
        transferability_rules=[
            "Transfers to alkaline niobates, tantalates, and titanates (e.g. K0.5Na0.5NbO3, KNbO3, LiNbO3, NaTaO3)",
            "High-temperature sintering (>1000 °C) must employ a closed crucible with sacrificial alkali-rich powder bed",
            "Potassium has even higher vapor pressure than sodium; K-containing analogs require lower sintering temperatures or increased packing density",
        ],
    ),
    # 5. Cu2ZnSnS4 (CZTS) Kesterite Binary Sulfide Interdiffusion & Liquid-Assisted Synthesis
    ReactionMechanismRecord(
        mechanism_id="MECH_CZTS_KESTERITE_BINARY_SULFIDES",
        source_material="Cu2ZnSnS4",
        source_doi="10.1002/zaac.201200279",
        source_citation="A. Lafond et al., Z. Anorg. Allg. Chem. 638, 2571 (2012)",
        crystal_structure_family="kesterite_A2BCX4",
        anion_chemistry="sulfide",
        precursors=["Cu2S", "ZnS", "SnS2"],
        precursor_classes=["binary_sulfide", "binary_sulfide", "binary_sulfide"],
        product_form="powder",
        synthesis_method="conventional_solid_state",
        reaction_environment={"atmosphere": "vacuum", "containment": "sealed_ampoule", "primary_T_C": 750.0},
        observed_decompositions=["SnS2 decomposition to volatile SnS(g) + 0.5 S2(g) above 650 °C if sulfur chemical potential drops"],
        observed_intermediate_phases=["Cu2SnS3 (CTS, monoclinic/cubic)", "Cu4SnS4"],
        competing_pathways=["ZnS rejection: Zn2+ incorporation into Cu2SnS3 lattice is endothermic at low temperatures; secondary ZnS remains unreacted if T < 700 °C"],
        rate_limiting_step="Zn2+ cation diffusion into the ternary Cu2SnS3 host lattice to complete kesterite cation ordering",
        transport_limitations="Tin sulfide volatility and ZnS low self-diffusivity require sealed containment and prolonged dwell",
        evidence_measurements=["synchrotron XRD", "in situ neutron diffraction", "differential thermal analysis"],
        observation_modality=ObservationModality.DIRECTLY_OBSERVED,
        source_evidence_snippet="Neutron powder diffraction identifies ternary Cu2SnS3 forming at 450 °C; full kesterite incorporation of ZnS occurs only above 720 °C under sulfur equilibrium.",
        author_interpretation="The reaction follows a two-step sequential mechanism: Cu2S + SnS2 -> Cu2SnS3 followed by Cu2SnS3 + ZnS -> Cu2ZnSnS4.",
        transferability_rules=[
            "Transfers to quaternary I2-II-IV-VI4 chalcogenides (e.g. Cu2FeSnS4, Cu2ZnSnSe4, Cu2CdSnS4, Ag2ZnSnS4)",
            "Ternary intermediate A2CX3 forms first, followed by high-temperature incorporation of the group-II cation",
            "Requires maintenance of group-IV chalcogenide chemical potential (SnS/SnS2 or GeS/GeS2) to avoid volatile tin loss",
        ],
    ),
    # 6. LiCoO2 Layered Oxide Solid-State Carbonate Interdiffusion
    ReactionMechanismRecord(
        mechanism_id="MECH_LICOO2_LAYERED_OXIDE_SOLID_STATE",
        source_material="LiCoO2",
        source_doi="10.1149/1.2056227",
        source_citation="J. N. Reimers & J. R. Dahn, J. Electrochem. Soc. 139, 2091 (1992)",
        crystal_structure_family="layered_rocksalt",
        anion_chemistry="oxide",
        precursors=["Li2CO3", "Co3O4"],
        precursor_classes=["alkali_carbonate", "mixed_valence_transition_metal_oxide"],
        product_form="powder",
        synthesis_method="conventional_solid_state",
        reaction_environment={"atmosphere": "air", "containment": "open_flow", "primary_T_C": 850.0},
        observed_decompositions=["Li2CO3 melting at 723 °C followed by oxidative decomposition with Co3O4"],
        observed_intermediate_phases=["lithium-deficient spinel Li_xCo2O4 (low-T phase < 450 °C)"],
        competing_pathways=["Formation of cubic spinel LT-LiCoO2 if calcined below 500 °C; high-temperature HT-LiCoO2 (R-3m) forms above 750 °C"],
        rate_limiting_step="Oxidative insertion of Li+ into cobalt oxide framework with cobalt valence change Co(2+/3+) -> Co(3+)",
        transport_limitations="Lithium volatility above 900 °C; requires oxygen overpressure to maintain Co(3+)",
        evidence_measurements=["in situ HT-XRD", "iodometric redox titration", "electrochemical cycling"],
        observation_modality=ObservationModality.DIRECTLY_OBSERVED,
        source_evidence_snippet="Reaction of Li2CO3 with Co3O4 in air at 800 °C produces high-temperature layered phase (R-3m). TGA demonstrates mass loss corresponding to CO2 evolution and oxygen uptake.",
        author_interpretation="The reaction is assisted by a transient liquid phase upon Li2CO3 melting at 723 °C, accelerating wetting of Co3O4 grains.",
        transferability_rules=[
            "Transfers to layered cathode oxides (e.g. LiNiO2, LiMnO2, NaCoO2, LiFePO4)",
            "Molten alkali carbonate flux accelerates initial coreaction before volatilization occurs",
            "Oxidizing atmosphere is mandatory to drive transition metal to the required +3 oxidation state",
        ],
    ),
]


class _CuratedMechanismRegistry:
    """Registry that supports:
    - len(registry)
    - iteration: for r in registry
    - indexing by int: registry[0]
    - lookup by str: registry["MECH-BaTiO3-SS-01"] or registry["MECH_BATIO3_PEROVSKITE_SOLID_STATE"]
    - .get(id, default=None) with case/hyphen/underscore normalization
    - membership: x in registry
    """
    def __init__(self, records: List[ReactionMechanismRecord]):
        self._records = list(records)
        self._by_id: Dict[str, ReactionMechanismRecord] = {}
        aliases = {
            "MECH-BaTiO3-SS-01": "MECH_BATIO3_PEROVSKITE_SOLID_STATE",
            "MECH-SrMoO4-Red-01": "MECH_SRMOO4_PEROVSKITE_REDUCTION",
            "MECH-CuInS2-SS-01": "MECH_CUINS2_CHALCOPYRITE_SEALED",
            "MECH-NaNbO3-SS-01": "MECH_NANBO3_ALKALINE_NIOBATE_SINTERING",
            "MECH-CZTS-SS-01": "MECH_CZTS_KESTERITE_BINARY_SULFIDES",
            "MECH-LiCoO2-SS-01": "MECH_LICOO2_LAYERED_OXIDE_SOLID_STATE",
        }
        for r in self._records:
            self._register(r.mechanism_id, r)
            self._register(r.source_material, r)
        for alias, real_id in aliases.items():
            if real_id in self._by_id:
                self._register(alias, self._by_id[real_id])

    def _register(self, key: str, r: ReactionMechanismRecord):
        self._by_id[key] = r
        self._by_id[key.lower()] = r
        clean = key.replace("-", "").replace("_", "").lower()
        self._by_id[clean] = r

    def get(self, key: str, default: Any = None) -> Optional[ReactionMechanismRecord]:
        if key in self._by_id:
            return self._by_id[key]
        clean = key.replace("-", "").replace("_", "").lower()
        return self._by_id.get(clean, default)

    def __getitem__(self, key: Union[int, str]) -> ReactionMechanismRecord:
        if isinstance(key, int):
            return self._records[key]
        res = self.get(key)
        if res is None:
            raise KeyError(key)
        return res

    def __iter__(self):
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, ReactionMechanismRecord):
            return item in self._records
        if isinstance(item, str):
            return self.get(item) is not None
        return False


CURATED_MECHANISM_REGISTRY = _CuratedMechanismRegistry(_RAW_CURATED_MECHANISMS)


# -----------------------------------------------------------------------------
# Chemically Intelligent Analog Retriever
# -----------------------------------------------------------------------------

class ChemicallyIntelligentAnalogRetriever:
    """Retrieves experimental synthesis mechanisms based on chemical, structural, and physical analogs.

    Enforces strict information leakage prevention: when running for a novel target in MODE_B,
    direct literature records for the target itself are excluded, compelling the planner to
    reason from related chemical systems.
    """

    def __init__(self, registry: Optional[List[ReactionMechanismRecord]] = None):
        self.registry = registry or CURATED_MECHANISM_REGISTRY

    def retrieve_analogs(
        self,
        target_formula: str,
        target_structure_family: Optional[str] = None,
        target_anion: Optional[str] = None,
        product_form: Optional[str] = None,
        exclude_exact_target: bool = True,
        top_k: int = 3,
    ) -> List[AnalogRetrievalMatch]:
        """Retrieve top-K most chemically relevant mechanism records with physical match rationales."""
        clean_target = target_formula.replace("(cr)", "").replace("(s)", "").strip()
        p_target, _ = try_parse(clean_target)
        if not p_target:
            return []

        target_elements = set(p_target.elements)
        # Determine target anion
        if not target_anion:
            if "O" in target_elements:
                target_anion = "oxide"
            elif "S" in target_elements:
                target_anion = "sulfide"
            elif "Se" in target_elements:
                target_anion = "selenide"
            elif "Te" in target_elements:
                target_anion = "telluride"
            elif any(e in target_elements for e in ("F", "Cl", "Br", "I")):
                target_anion = "halide"
            else:
                target_anion = "intermetallic"

        # Auto-infer structure family if not provided
        if not target_structure_family:
            target_structure_family = self._infer_structure_family(clean_target, p_target.composition)

        scored_records: List[Tuple[ReactionMechanismRecord, float, Dict[str, Any]]] = []

        for rec in self.registry:
            # Leakage Control: exclude exact target material if requested
            if exclude_exact_target:
                clean_src = rec.source_material.replace("(cr)", "").replace("(s)", "").strip()
                if clean_src.lower() == clean_target.lower():
                    continue

            score, match_rationale = self._evaluate_chemical_similarity(
                target_formula=clean_target,
                target_elements=target_elements,
                target_structure=target_structure_family,
                target_anion=target_anion,
                product_form=product_form,
                mechanism_record=rec,
            )

            if score > 0.2:
                scored_records.append(AnalogRetrievalMatch(rec, round(score, 3), match_rationale))

        scored_records.sort(key=lambda x: x.score, reverse=True)
        return scored_records[:top_k]

    def _infer_structure_family(self, formula: str, comp: Dict[str, float]) -> str:
        """Infer probable crystal structure family from stoichiometry and elemental identities."""
        metals = [el for el in comp if el not in ("O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "H")]
        anions = [el for el in comp if el in ("O", "S", "Se", "Te", "F", "Cl", "Br", "I")]

        metal_count = sum(comp[m] for m in metals)
        anion_count = sum(comp[a] for a in anions)

        if len(metals) == 2 and "O" in comp:
            m1, m2 = metals[0], metals[1]
            c1, c2 = comp[m1], comp[m2]
            if abs(c1 - 1.0) < 0.1 and abs(c2 - 1.0) < 0.1 and abs(comp["O"] - 3.0) < 0.1:
                return "perovskite_ABO3"
            elif abs(c1 - 1.0) < 0.1 and abs(c2 - 2.0) < 0.1 and abs(comp["O"] - 4.0) < 0.1:
                return "spinel_AB2O4"
            elif abs(c1 - 2.0) < 0.1 and abs(c2 - 1.0) < 0.1 and abs(comp["O"] - 4.0) < 0.1:
                return "spinel_AB2O4"
            elif abs(c1 - 1.0) < 0.1 and abs(c2 - 1.0) < 0.1 and abs(comp["O"] - 2.0) < 0.1:
                return "delafossite_ABO2"

        # Double perovskite e.g. Sr2FeMoO6 -> A2BB'O6
        if len(metals) == 3 and "O" in comp:
            if abs(comp["O"] - 6.0) < 0.2:
                return "perovskite_ABO3" # Double perovskite variant

        # Chalcopyrite I-III-VI2
        if len(metals) == 2 and ("S" in comp or "Se" in comp):
            c_anion = comp.get("S", 0.0) + comp.get("Se", 0.0)
            if abs(c_anion - 2.0) < 0.1 and abs(comp[metals[0]] - 1.0) < 0.1:
                return "chalcopyrite_ABC2"

        # Kesterite / Stannite I2-II-IV-VI4
        if len(metals) == 3 and ("S" in comp or "Se" in comp):
            c_anion = comp.get("S", 0.0) + comp.get("Se", 0.0)
            if abs(c_anion - 4.0) < 0.2:
                return "kesterite_A2BCX4"

        return "unknown_structure"

    def _evaluate_chemical_similarity(
        self,
        target_formula: str,
        target_elements: Set[str],
        target_structure: str,
        target_anion: str,
        product_form: Optional[str],
        mechanism_record: ReactionMechanismRecord,
    ) -> Tuple[float, Dict[str, Any]]:
        """Multi-criteria evaluation of mechanism applicability between analog and target."""
        score = 0.0
        shared_features: List[str] = []
        differences: List[str] = []

        rec_target = mechanism_record.source_material.replace("(cr)", "").replace("(s)", "").strip()
        p_rec, _ = try_parse(rec_target)
        rec_elements = set(p_rec.elements) if p_rec else set()

        # 1. Structure Family Match (Weight: 0.35)
        if target_structure and mechanism_record.crystal_structure_family:
            if target_structure.lower() in mechanism_record.crystal_structure_family.lower() or \
               mechanism_record.crystal_structure_family.lower() in target_structure.lower():
                score += 0.35
                shared_features.append(f"Matching crystallographic structural family: {mechanism_record.crystal_structure_family}")
            else:
                differences.append(f"Different crystal structure: target is {target_structure}, source is {mechanism_record.crystal_structure_family}")

        # 2. Anion Chemistry Match (Weight: 0.25)
        if target_anion.lower() == mechanism_record.anion_chemistry.lower():
            score += 0.25
            shared_features.append(f"Identical anion chemistry: {target_anion}")
        else:
            differences.append(f"Anion chemistry mismatch: target is {target_anion}, source is {mechanism_record.anion_chemistry}")

        # 3. Elemental Co-occurrence and Periodic Group Analogy (Weight: 0.25)
        shared_el = target_elements.intersection(rec_elements)
        if shared_el:
            score += 0.15 * (len(shared_el) / max(len(target_elements), 1))
            shared_features.append(f"Shared elements: {', '.join(sorted(shared_el))}")

        # Periodic group substitution (e.g. In/Ga, Ba/Sr/Ca, Nb/Ta, S/Se)
        group_analogies = self._detect_periodic_analogies(target_elements, rec_elements)
        if group_analogies:
            score += 0.10 * min(len(group_analogies), 2)
            for pair in group_analogies:
                shared_features.append(f"Isovalent periodic group analogy: {pair[0]} (target) <-> {pair[1]} (source)")

        # 4. Product Form and Synthesis Method Match (Weight: 0.15)
        if product_form and product_form != "unspecified":
            if product_form.lower() in mechanism_record.product_form.lower() or \
               mechanism_record.product_form.lower() in product_form.lower():
                score += 0.15
                shared_features.append(f"Matching intended product form: {product_form}")
            else:
                differences.append(f"Product form variation: requested {product_form}, source studied {mechanism_record.product_form}")
        else:
            score += 0.08

        rationale = {
            "source_material": mechanism_record.source_material,
            "source_doi": mechanism_record.source_doi,
            "crystal_family": mechanism_record.crystal_structure_family,
            "shared_features": shared_features,
            "differences": differences,
            "observation_modality": mechanism_record.observation_modality.value,
            "primary_mechanism": mechanism_record.rate_limiting_step,
        }

        return score, rationale

def detect_periodic_analogies(target_el: Set[str], source_el: Set[str]) -> List[Tuple[str, str]]:
    """Identify isovalent cation or anion pairs across periodic groups from first principles."""
    pairs: List[Tuple[str, str]] = []
    for t_item in sorted(target_el):
        try:
            t_grp = Element(t_item).group
        except Exception:
            continue
        for s_item in sorted(source_el):
            if t_item == s_item:
                continue
            try:
                s_grp = Element(s_item).group
                if t_grp == s_grp:
                    pairs.append((t_item, s_item))
            except Exception:
                continue
    return pairs


# -----------------------------------------------------------------------------
# Chemically Intelligent Analog Retriever
# -----------------------------------------------------------------------------

# (Note: ChemicallyIntelligentAnalogRetriever is above; exposing helper on both classes)
ChemicallyIntelligentAnalogRetriever._detect_periodic_analogies = staticmethod(detect_periodic_analogies)


# -----------------------------------------------------------------------------
# Mechanism Transferability Evaluator
# -----------------------------------------------------------------------------

class MechanismTransferabilityEvaluator:
    """Evaluates whether an experimentally documented reaction mechanism physically transfers to a novel target.

    Never copies temperatures, dwell times, or atmospheres directly.
    Calculates material-specific differences:
    1. Redox & Oxidation State Stability: Checks cation valences under the source atmosphere.
    2. Thermodynamics & Competing Sinks: Calculates target formation free energy and hull stability.
    3. Volatility & Containment: Checks if target contains volatile components (e.g. K, Na, S, Se, SnO).
    4. Tammann Temperature Scaling: Adjusts processing temperature by the ratio of Tammann temperatures.
    """

    _detect_periodic_analogies = staticmethod(detect_periodic_analogies)

    def __init__(self, reasoning_engine: Optional[PhysicsReasoningEngine] = None):
        self.reasoning = reasoning_engine or PhysicsReasoningEngine()
        self.mp = MPClient()

    def evaluate_transfer(
        self,
        target_formula: str,
        mechanism: ReactionMechanismRecord,
        requested_product_form: Optional[str] = None,
        requested_atmosphere: Optional[str] = None,
        product_form: Optional[str] = None,
    ) -> MechanismTransferEvaluation:
        """Perform comprehensive physical evaluation of mechanism transferability."""
        if product_form and not requested_product_form:
            requested_product_form = product_form
        clean_target = target_formula.replace("(cr)", "").replace("(s)", "").strip()
        p_target, _ = try_parse(clean_target)
        target_elements = set(p_target.elements) if p_target else set()

        differences: Dict[str, Any] = {}
        shared_features: List[str] = []
        risks: List[str] = []
        intermediates: List[str] = []
        competing_sinks: List[str] = []
        is_incompatible = False
        requires_adaptation = False

        # --- 1. Oxidation State and Redox Assessment ---
        source_atm = mechanism.reaction_environment.get("atmosphere", "air").lower()
        target_redox_req, redox_note = self._assess_target_redox_requirements(clean_target, target_elements)

        if "reducing" in target_redox_req and "air" in source_atm:
            requires_adaptation = True
            differences["redox"] = {
                "source_atmosphere": source_atm,
                "target_requirement": target_redox_req,
                "issue": f"Target contains sensitive low-valent cations ({redox_note}); source air atmosphere will over-oxidize the target.",
            }
            risks.append(f"Oxidation hazard: Target requires {target_redox_req}; using source air atmosphere will precipitate over-oxidized secondary phases.")
        elif "oxidizing" in target_redox_req and "reducing" in source_atm:
            requires_adaptation = True
            differences["redox"] = {
                "source_atmosphere": source_atm,
                "target_requirement": target_redox_req,
                "issue": f"Target requires oxidizing conditions ({redox_note}); source reducing atmosphere will reduce cations to metal.",
            }
            risks.append("Reduction hazard: Source atmosphere is reducing, which will destabilize target high-valent cations.")
        else:
            shared_features.append(f"Compatible redox environment ({source_atm}) preserves target cation oxidation states.")

        # --- 2. Volatility & Chemical Potential of Gaseous/Vapor Species ---
        def _is_volatile_element(el_sym: str) -> bool:
            try:
                el = Element(el_sym)
                return (
                    el.is_alkali
                    or (el.group == 16 and el_sym != "O")
                    or (el.group == 15 and el_sym != "N")
                    or el_sym in ("Pb", "Bi", "Cd", "Zn")
                )
            except Exception:
                return False

        volatile_target_species = [el for el in target_elements if _is_volatile_element(el)]
        volatile_source_species = [
            el for el in mechanism.precursors
            if any(_is_volatile_element(v) for v in (try_parse(el)[0].elements if try_parse(el)[0] else [el]))
        ]

        if volatile_target_species and not volatile_source_species:
            requires_adaptation = True
            differences["volatility"] = {
                "volatile_target_elements": volatile_target_species,
                "source_containment": mechanism.reaction_environment.get("containment", "open_flow"),
                "issue": f"Target contains volatile elements ({', '.join(volatile_target_species)}) not present in source mechanism; requires closed containment or sacrificial bed.",
            }
            risks.append(f"Volatile loss: High vapor pressure of {', '.join(volatile_target_species)} above 800 °C requires sealed ampoule or sacrificial powder packing.")
        elif volatile_target_species:
            shared_features.append(f"Both source and target manage volatile species ({', '.join(volatile_target_species)}) via controlled containment.")

        # Check for higher-period alkali volatility (e.g. K vs Na, Rb vs K)
        target_alkalis = [el for el in target_elements if Element(el).is_alkali]
        mech_p, _ = try_parse(mechanism.source_material)
        source_alkalis = [el for el in mech_p.elements if Element(el).is_alkali] if mech_p else []
        if target_alkalis and source_alkalis and max(Element(a).row for a in target_alkalis) > min(Element(a).row for a in source_alkalis):
            higher_alkali = max(target_alkalis, key=lambda a: Element(a).row)
            lower_alkali = min(source_alkalis, key=lambda a: Element(a).row)
            requires_adaptation = True
            differences["alkali_volatility_scaling"] = f"{higher_alkali}+ has significantly higher vapor pressure than {lower_alkali}+ at sintering temperatures; requires ~50-80 °C lower sintering temperature or higher sacrificial packing density."
            risks.append(f"Alkali volatility differential ({higher_alkali} > {lower_alkali}): Sintering temperature must be reduced below source setpoint to prevent alkali loss.")

        # --- 3. Tammann Temperature and Processing Temperature Scaling ---
        source_T_C = mechanism.reaction_environment.get("primary_T_C", 950.0)
        source_T_K = source_T_C + 273.15

        target_Tammann_C, source_Tammann_C, tammann_note = self._calculate_tammann_scaling(clean_target, mechanism.source_material)
        delta_T_C = round(target_Tammann_C - source_Tammann_C, 1)
        recommended_T_C = round(source_T_C + delta_T_C, 0)

        differences["temperature_scaling"] = {
            "source_nominal_T_C": source_T_C,
            "source_Tammann_T_C": source_Tammann_C,
            "target_Tammann_T_C": target_Tammann_C,
            "recommended_shift_C": delta_T_C,
            "recommended_target_T_C": recommended_T_C,
            "explanation": tammann_note,
        }

        # --- 4. Intermediate Phase Transferred Hypotheses ---
        intermediates = self._synthesize_transferred_intermediates(clean_target, mechanism)

        # --- 5. Thermodynamic Driving Force & Competing Sinks ---
        mp_entry = self.mp.get_entry(clean_target)
        if mp_entry:
            ehull = mp_entry.get("energy_above_hull_eV_atom", 0.0)
            if ehull > 0.08: # > 80 meV/atom above hull
                requires_adaptation = True
                differences["convex_hull_stability"] = f"Target is metastable on Materials Project convex hull (Ehull = {ehull:.3f} eV/atom); kinetic trapping required."
                risks.append(f"Thermodynamic metastability: Target is {ehull*1000:.1f} meV/atom above convex hull; competing phases may form preferentially.")
            else:
                shared_features.append(f"Target is thermodynamically stable or near hull (Ehull = {ehull:.3f} eV/atom).")
        else:
            differences["materials_project"] = "0 K DFT ground state entry unavailable; thermodynamic feasibility unvalidated at DFT level."

        # Detect competing secondary sinks
        competing_sinks = self._identify_target_competing_sinks(clean_target, target_elements, mechanism=mechanism)

        # --- 6. Determine Final Verdict ---
        if is_incompatible:
            verdict = TransferabilityVerdict.TRANSFER_PHYSICALLY_INCOMPATIBLE
            justification = "Physically incompatible: Fundamental thermodynamic contradiction or irreversible phase destruction prevents mechanism transfer."
        elif requires_adaptation:
            verdict = TransferabilityVerdict.TRANSFER_REQUIRES_ADAPTATION
            justification = (
                f"Mechanism transfer requires physical adaptation: {len(risks)} adjustment(s) needed "
                f"(redox, volatility, or temperature scaling of {delta_T_C:+.0f} °C). "
                f"Source mechanism provides a valid qualitative pathway but cannot be copied verbatim."
            )
        elif len(shared_features) >= 2 and not risks:
            verdict = TransferabilityVerdict.TRANSFER_SUPPORTED_BY_EVIDENCE
            justification = "Mechanism transfer supported by chemical evidence: High structural and isoelectronic correspondence with compatible thermodynamic driving force."
        else:
            verdict = TransferabilityVerdict.TRANSFER_PHYSICALLY_PLAUSIBLE
            justification = "Mechanism transfer is physically plausible: Shared structural family and bonding characteristics allow transferred intermediate pathway as a working scientific hypothesis."

        return MechanismTransferEvaluation(
            target_formula=clean_target,
            mechanism_id=mechanism.mechanism_id,
            source_material=mechanism.source_material,
            source_doi=mechanism.source_doi,
            verdict=verdict,
            shared_chemical_features=shared_features,
            chemical_and_physical_differences=differences,
            recommended_temperature_adjustment_C=delta_T_C,
            recommended_target_temperature_C=recommended_T_C,
            recommended_atmosphere_adjustment=target_redox_req if "reducing" in target_redox_req or "oxidizing" in target_redox_req else None,
            recommended_intermediate_hypotheses=intermediates,
            potential_competing_sinks=competing_sinks,
            risk_factors=risks,
            justification=justification,
        )

    def _assess_target_redox_requirements(self, target: str, elements: Set[str]) -> Tuple[str, str]:
        """Assess required redox environment to stabilize target cation oxidation states from first principles."""
        p, _ = try_parse(target.replace("(cr)", "").replace("(s)", "").strip())
        if not p:
            return "air_or_inert", "Standard valence"

        comp = p.composition.as_dict()
        if "O" not in elements:
            return "inert_or_vacuum", "Non-oxide requires inert atmosphere or vacuum"

        fixed_valences = {
            "Li": 1.0, "Na": 1.0, "K": 1.0, "Rb": 1.0, "Cs": 1.0,
            "Be": 2.0, "Mg": 2.0, "Ca": 2.0, "Sr": 2.0, "Ba": 2.0,
            "Al": 3.0, "Ga": 3.0, "In": 3.0, "Sc": 3.0, "Y": 3.0, "La": 3.0,
            "Si": 4.0, "P": 5.0, "B": 3.0,
            "O": -2.0, "F": -1.0, "Cl": -1.0, "Br": -1.0, "I": -1.0, "S": -2.0,
        }

        total_anion = comp.get("O", 0.0) * (-2.0)
        fixed_cat = sum(comp[el] * fixed_valences[el] for el in comp if el in fixed_valences and el != "O")
        non_fixed = [el for el in comp if el not in fixed_valences and el != "O"]

        if len(non_fixed) == 1:
            tm = non_fixed[0]
            el_tm = Element(tm)
            grp = el_tm.group
            ox = (-total_anion - fixed_cat) / comp[tm]
            if grp in (9, 10) and ox >= 2.5:
                return "pure_oxygen", f"Requires pure flowing O2 / oxygen overpressure to maintain {tm}({ox:.0f}+) and prevent reduction"
            if grp == 6 and el_tm.row == 4 and ox == 4.0:
                return "pure_oxygen", f"Requires oxygen overpressure to stabilize metastable {tm}(4+)"
            if grp == 5 and ox < 4.5:
                return "inert_or_controlled_pO2", f"Requires controlled oxygen chemical potential to stabilize intermediate {tm}({ox:.0f}+)"
            if grp == 4 and ox < 3.5:
                return "reducing_H2_Ar", f"Requires low-valent {tm}({ox:.0f}+)"
            if grp in (7, 8) and ox < 2.5:
                return "inert_or_controlled_pO2", f"Requires inert atmosphere to prevent oxidation of {tm}({ox:.0f}+)"
        elif any(Element(e).group in (6, 7) and Element(e).is_transition_metal for e in elements) and (
            any(Element(e).group in (8, 9, 10) and Element(e).is_transition_metal for e in elements)
            or any(Element(e).is_alkaline for e in elements)
        ):
            return "reducing_H2_Ar", "Requires mixed valence stabilized under forming gas (reducing 5% H2/Ar)"

        return "air_or_inert", "Standard oxide/chalcogenide valence"

    def _resolve_melting_point_C(self, formula: str) -> Tuple[float, str]:
        """Return (melting_point_C, source_note) for a compound, using the best available data.

        Resolution order:
          1. physics/kinetics/melting_points.py curated experimental table (get_precursor_melting_point_K)
          2. MP client entry for the compound
          3. Highest precursor binary-oxide melting point from pymatgen elements (structural upper bound)
          4. Conservative default of 1400 °C with a WARNING log
        """
        # 1. Curated experimental table (covers common precursors and many oxides/sulfides)
        tm_k = get_precursor_melting_point_K(formula)
        if tm_k is not None:
            return tm_k - 273.15, f"experimental table (get_precursor_melting_point_K)"

        # 2. Materials Project DFT entry (formation energy proxy is unreliable for Tm, skip)
        #    MP does not expose experimental Tm via the standard entry; skip to avoid stale data.

        # 3. Structural upper bound: highest melting point among the target's constituent elements
        try:
            from pymatgen.core import Composition, Element
            comp = Composition(formula)
            best_tm_k: Optional[float] = None
            best_el: str = ""
            for el in comp.elements:
                el_tm = el.melting_point  # pymatgen Element attribute (K), may be None
                if el_tm is not None and (best_tm_k is None or el_tm > best_tm_k):
                    best_tm_k = float(el_tm)
                    best_el = el.symbol
            if best_tm_k is not None:
                return best_tm_k - 273.15, f"element upper bound ({best_el} Tm={best_tm_k:.0f} K)"
        except Exception:
            pass

        # 4. Final fallback with explicit WARNING
        log.warning(
            "Melting point for %s unavailable from experimental table or pymatgen elements; "
            "using conservative default of 1400 °C for Tammann scaling.", formula
        )
        return 1400.0, "default (1400 °C; no data found)"

    def _calculate_tammann_scaling(self, target: str, source: str) -> Tuple[float, float, str]:
        """Calculate Tammann temperatures (0.5 * T_melt_K) to scale processing temperature.

        Melting points are resolved in priority order:
          1. Curated experimental table (get_precursor_melting_point_K)
          2. Pymatgen element upper bound
          3. Conservative 1400 °C default (logged as WARNING)
        No hardcoded per-compound lookup table is used.
        """
        t_melt_target, target_src = self._resolve_melting_point_C(target)
        t_melt_source, source_src = self._resolve_melting_point_C(source)

        # Tammann temperature in °C = 0.5 * (T_melt_C + 273.15) - 273.15
        tammann_target = 0.5 * (t_melt_target + 273.15) - 273.15
        tammann_source = 0.5 * (t_melt_source + 273.15) - 273.15

        note = (
            f"Tammann temperature shift derived from refractory melting scales: "
            f"{target} (T_melt ≈ {t_melt_target:.0f} °C [{target_src}], "
            f"T_Tammann ≈ {tammann_target:.0f} °C) vs "
            f"{source} (T_melt ≈ {t_melt_source:.0f} °C [{source_src}], "
            f"T_Tammann ≈ {tammann_source:.0f} °C)."
        )
        return round(tammann_target, 1), round(tammann_source, 1), note

    def _synthesize_transferred_intermediates(self, target: str, mechanism: ReactionMechanismRecord) -> List[str]:
        """Project observed intermediate phases from source mechanism onto target elemental system.

        Uses cation substitution driven by periodic-group analogy and the mechanism record's
        observed_intermediate_phases list.  No hardcoded per-material if/elif chains.
        """
        p_target, _ = try_parse(target)
        if not p_target:
            return []

        # Build element sets from both sides so we can derive the substitution map
        p_source, _ = try_parse(mechanism.source_material)
        target_elements: Set[str] = set(p_target.elements)
        source_elements: Set[str] = set(p_source.elements) if p_source else set()

        # Derive a cation substitution map: source_el → target_el for chemically analogous pairs
        analogy_pairs = self._detect_periodic_analogies(target_elements, source_elements)
        sub_map: Dict[str, str] = {}
        for t_el, s_el in analogy_pairs:
            # Only override if we have not yet mapped this source element
            if s_el not in sub_map:
                sub_map[s_el] = t_el  # source → target

        intermediates: List[str] = []
        family = mechanism.crystal_structure_family.lower()
        anion = mechanism.anion_chemistry.lower()

        # --- Transfer observed intermediate phases from the mechanism record ---
        for phase_desc in mechanism.observed_intermediate_phases:
            if not phase_desc:
                continue
            # Extract the formula token (before any parenthetical comment)
            formula_token = phase_desc.split("(")[0].strip().split()[0].strip()
            transferred_formula = formula_token
            # Apply cation substitution: replace each source element symbol with target analog
            for s_el, t_el in sub_map.items():
                if s_el in transferred_formula and s_el != t_el:
                    # Use word-boundary-aware replacement to avoid partial matches
                    # e.g. replace "In" but not the "In" inside "InNb"
                    import re as _re
                    transferred_formula = _re.sub(
                        r"(?<![A-Za-z])" + _re.escape(s_el) + r"(?![a-z])",
                        t_el,
                        transferred_formula,
                    )
            suffix = f"transferred {family.split('_')[0]} intermediate from {mechanism.source_material}"
            if transferred_formula != formula_token:
                intermediates.append(f"{transferred_formula} ({suffix}; original: {formula_token})")
            else:
                # Intermediate formula did not contain source-specific cations — keep as-is
                intermediates.append(f"{formula_token} ({suffix})")

        # --- Structure-family-aware supplemental intermediates from first principles ---
        # These derive from documented crystal-chemical rules, not from named materials.

        chalcogen = "Se" if "Se" in target_elements else ("S" if "S" in target_elements else None)
        metals = [el for el in p_target.elements if el not in {"O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I"}]

        if "chalcopyrite" in family and chalcogen and len(metals) == 2:
            # ABC2 chalcopyrite → AB5X8 defect-spinel intermediate is well-documented
            # (e.g. CuInS2 → CuIn5S8, CuGaS2 → CuGa5S8)
            minority, majority = metals[0], metals[1]
            # Pick the cation with the higher group number as the 5× majority (In, Ga, Al over Cu)
            # Heuristic: later group = higher CN / spinel B-site preference
            try:
                from pymatgen.core import Element as _El
                g0 = _El(metals[0]).group if hasattr(_El(metals[0]), "group") else 11
                g1 = _El(metals[1]).group if hasattr(_El(metals[1]), "group") else 11
            except Exception:
                g0, g1 = 11, 13
            if g1 > g0:
                minority, majority = metals[0], metals[1]
            else:
                minority, majority = metals[1], metals[0]
            spinel_formula = f"{minority}{majority}5{chalcogen}8"
            if spinel_formula not in " ".join(intermediates):
                intermediates.append(
                    f"{spinel_formula} (AB5X8 defect-spinel, structure-family intermediate for {family})"
                )

        elif "kesterite" in family and chalcogen and len(metals) >= 3:
            # A2BCX4 kesterite → ternary A2CX3 intermediate is well-documented
            # Identify the A-site (Group 11 cation, e.g. Cu) and B/C-sites
            try:
                from pymatgen.core import Element as _El
                sorted_metals = sorted(metals, key=lambda m: _El(m).group if hasattr(_El(m), "group") else 99)
            except Exception:
                sorted_metals = metals
            a_site = sorted_metals[0]  # Lowest group → Cu-like, A-site
            remaining = sorted_metals[1:]
            if remaining:
                c_site = remaining[-1]  # Highest group → Sn-like, C-site
                ternary = f"{a_site}2{c_site}{chalcogen}3"
                if ternary not in " ".join(intermediates):
                    intermediates.append(
                        f"{ternary} (A2CX3 ternary intermediate, transferred {family} pathway)"
                    )

        elif "perovskite" in family and "O" in target_elements and len(metals) >= 2:
            # ABO3 perovskite → A2BO4 Ruddlesden-Popper or layered intermediate is widely reported
            a_site = metals[0]
            b_site = metals[1] if len(metals) > 1 else metals[0]
            rp_formula = f"{a_site}2{b_site}O4"
            if rp_formula not in " ".join(intermediates):
                intermediates.append(
                    f"{rp_formula} (A2BO4 Ruddlesden-Popper / layered intermediate, transferred {family} pathway)"
                )
            # For volatile B-site oxides: note the binary oxide trap intermediate
            volatile_bsites = {m for m in metals[1:] if Element(m).group in (5, 6, 7) and Element(m).row >= 4}
            for b in volatile_bsites:
                # Identify stable A-site molybdate/vanadate/etc. trap
                trap = f"{metals[0]}{b}O4"
                if trap not in " ".join(intermediates):
                    intermediates.append(
                        f"{trap} (scheelite/wolframite A-B-O4 volatile-trapping intermediate; "
                        f"{b} forms volatile oxide if not trapped)"
                    )

        elif any(Element(el).group == 5 for el in target_elements):
            # Alkali group-5 refractory: documented alkali-deficient secondary phases
            alkalis = [el for el in target_elements if Element(el).is_alkali]
            refractory = [el for el in target_elements if Element(el).group == 5]
            if alkalis and refractory:
                ref_el = refractory[0]
                for alk in alkalis:
                    deficient = f"{alk}2{ref_el}4O11"
                    if deficient not in " ".join(intermediates):
                        intermediates.append(
                            f"{deficient} (alkali-deficient {ref_el}-rich secondary phase; "
                            f"forms if {alk} volatilizes during sintering)"
                        )

        return intermediates

    def _identify_target_competing_sinks(
        self,
        target: str,
        elements: Set[str],
        mechanism: Optional[ReactionMechanismRecord] = None,
    ) -> List[str]:
        """Identify competing thermodynamic sinks for the target system.

        Strategy (no hardcoded per-material if/elif):
          1. If a mechanism record is provided, transfer competing_pathway phases by applying the
             periodic-group cation substitution map (source → target elements).
          2. Apply generalised chemical-class rules derived from the target element set:
             - Volatile B-site oxide formers (Mo, V, W, Re in oxide targets)
             - Alkali-deficient niobate/tantalate phases
             - Binary chalcogenide secondary phases
             - Alkaline-earth-rich layered oxides (stoichiometrically excess A-site)
        Never matches on specific element tuples.
        """
        sinks: List[str] = []

        # 1. Transfer competing pathways from mechanism record via cation substitution
        if mechanism is not None:
            p_source, _ = try_parse(mechanism.source_material)
            source_elements: Set[str] = set(p_source.elements) if p_source else set()
            analogy_pairs = self._detect_periodic_analogies(elements, source_elements)
            sub_map: Dict[str, str] = {}
            for t_el, s_el in analogy_pairs:
                if s_el not in sub_map:
                    sub_map[s_el] = t_el  # source_el → target_el

            import re as _re
            for pathway_text in mechanism.competing_pathways:
                # Extract compound-like tokens (capitalized letter sequences with digits)
                tokens = _re.findall(r"[A-Z][a-z]?[0-9]*(?:[A-Z][a-z]?[0-9]*)*", pathway_text)
                for tok in tokens:
                    transferred = tok
                    for s_el, t_el in sub_map.items():
                        if s_el != t_el:
                            transferred = _re.sub(
                                r"(?<![A-Za-z])" + _re.escape(s_el) + r"(?![a-z])",
                                t_el,
                                transferred,
                            )
                    # Only add if it looks like a plausible formula (has at least one letter and digit)
                    if _re.search(r"[A-Z]", transferred) and _re.search(r"[0-9]", transferred):
                        sink_note = (
                            f"{transferred} (transferred competing sink from "
                            f"{mechanism.source_material} pathway; original token: {tok})"
                            if transferred != tok
                            else f"{tok} (competing sink from {mechanism.source_material} pathway)"
                        )
                        if sink_note not in sinks:
                            sinks.append(sink_note)

        # 2. Generalised chemical-class rules — driven by target element set, no specific element tuples
        p_target, _ = try_parse(target)
        metals = [el for el in elements if el not in {"O", "S", "Se", "Te", "N", "P", "F", "Cl", "Br", "I"}] if elements else []

        # --- Rule A: Volatile transition-metal oxide formers & Scheelite secondary sinks ---
        v_metals = [el for el in metals if Element(el).group in (5, 6, 7) and Element(el).row >= 4]
        for v in v_metals:
            if "O" in elements:
                # Highest-valence oxide of the volatile metal is a competing sink
                v_grp = Element(v).group
                oxide = f"{v}2O5" if v_grp == 5 else (f"{v}O3" if v_grp == 6 else f"{v}2O7")
                note = (
                    f"{oxide} (volatile {v}-oxide sink; forms if pO2 is too high or "
                    f"temperature exceeds {v}O_x stability window)"
                )
                if note not in sinks:
                    sinks.append(note)
            # Metal reduction product if over-reduced
            note_metal = (
                f"{v} metal (over-reduction sink; forms if pO2 is too low or "
                f"reducing atmosphere is applied beyond thermodynamic window)"
            )
            if note_metal not in sinks:
                sinks.append(note_metal)

        # Scheelite / molybdate / tungstate phase formation (A-B''-O4):
        # When alkaline earth and Group 6 transition metal coexist in an oxide,
        # the fully oxidized scheelite ABO4 phase is a primary thermodynamic sink if pO2 is too high.
        alkaline_earths = [el for el in metals if Element(el).is_alkaline]
        g6_metals = [el for el in metals if Element(el).group == 6]
        for ae in alkaline_earths:
            for g6 in g6_metals:
                scheelite = f"{ae}{g6}O4"
                note_sch = (
                    f"{scheelite} (scheelite-type secondary phase; thermodynamic sink formed if "
                    f"pO2 is too high or oxidation of {g6} occurs)"
                )
                if note_sch not in sinks:
                    sinks.append(note_sch)

        # Transition metal binary oxide sinks
        tm_elements = [el for el in metals if Element(el).is_transition_metal and Element(el).group in (6, 7, 8, 9, 10, 11)]
        for tm in tm_elements:
            if "O" in elements:
                ox_list = [
                    f"{tm}O" if ox == 2.0 else (f"{tm}2O3" if ox == 3.0 else (f"{tm}O2" if ox == 4.0 else f"{tm}2O"))
                    for ox in Element(tm).common_oxidation_states if ox > 0
                ]
                if Element(tm).group == 8:
                    ox_list.append(f"{tm}3O4")
                if ox_list:
                    s_sink = f"{' / '.join(sorted(set(ox_list)))} (binary {tm}-oxide secondary sink)"
                    if s_sink not in sinks:
                        sinks.append(s_sink)

        # --- Rule B: Alkali-metal-deficient group-5 refractory phases ---
        alkalis = [el for el in metals if Element(el).is_alkali]
        refractories = [el for el in metals if Element(el).group == 5]
        if alkalis and refractories and "O" in elements:
            for alk in alkalis:
                for ref in refractories:
                    deficient = f"{alk}2{ref}4O11"
                    note = (
                        f"{deficient} (alkali-deficient {ref}-rich phase; "
                        f"forms if {alk} volatilizes; inhibits densification)"
                    )
                    if note not in sinks:
                        sinks.append(note)
                    # Alkali-excess phase (surface layer)
                    excess = f"{alk}3{ref}O4"
                    note_ex = (
                        f"{excess} (alkali-rich surface phase; forms if {alk} segregates at grain boundaries)"
                    )
                    if note_ex not in sinks:
                        sinks.append(note_ex)

        # --- Rule C: Binary chalcogenide secondary phases ---
        chalcogens = [el for el in elements if Element(el).group == 16 and el != "O"]
        if chalcogens:
            x = chalcogens[0]
            for m in metals:
                if not (Element(m).is_alkali or (Element(m).group in (5, 6, 7) and Element(m).row >= 4)):
                    # Common stoichiometries: M2X, MX, M2X3
                    for stoich in [f"{m}2{x}", f"{m}{x}", f"{m}2{x}3"]:
                        note = f"{stoich} (binary {x}-chalcogenide competing sink)"
                        if note not in sinks:
                            sinks.append(note)
                            break  # one entry per metal to avoid flooding

        # --- Rule D: Alkaline-earth-rich layered oxide (A-site excess) ---
        b_site_oxides = [
            el for el in metals
            if not Element(el).is_alkaline and not (Element(el).group in (5, 6, 7) and Element(el).row >= 4)
        ]
        if alkaline_earths and b_site_oxides and "O" in elements:
            a_el = alkaline_earths[0]
            b_el = b_site_oxides[0]
            b_el = b_site_oxides[0]
            # A2BO4 Ruddlesden-Popper phase (forms if A/B ratio exceeds stoichiometry)
            rp = f"{a_el}2{b_el}O4"
            note_rp = (
                f"{rp} (Ruddlesden-Popper / layered-perovskite secondary phase; "
                f"forms if {a_el}/{b_el} ratio exceeds target stoichiometry)"
            )
            if note_rp not in sinks:
                sinks.append(note_rp)

        return sinks
