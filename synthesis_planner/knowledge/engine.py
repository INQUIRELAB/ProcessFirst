"""Physics Reasoning Engine (Generalized, Source-Grounded).

Connects structured knowledge claims with finite-temperature thermodynamic data,
redox stability envelopes, precursor decomposition pathways, volatility bounds,
and solid-state kinetic solvers across the entire periodic table.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ContainmentKind,
    KineticSpecification,
    PhysicalPhase,
    ProcessingStage,
    ProcessingStageKind,
    ScientificSynthesisContract,
    SynthesisMethod,
    TargetSpecification,
)
from synthesis_planner.chem.formula import (
    COMMON_GASES,
    balance_reaction,
    chemical_family,
    parse_formula,
    try_parse,
)
from pymatgen.core import Composition, Element
from synthesis_planner.knowledge.representation import (
    AmpoulePressureAssessment,
    ClassifiedClaim,
    ClassifiedReasoningDossier,
    ClaimKind,
    CompetingPhases,
    EvidenceStatus,
    KineticProfile,
    KnowledgeClaim,
    KnowledgeProvenance,
    MaterialIdentity,
    PrecursorDecomposition,
    RedoxProfile,
    VolatilityProfile,
)
from synthesis_planner.physics.kinetics.melting_points import (
    get_precursor_melting_point_K,
    get_refractory_bottleneck,
)
from synthesis_planner.physics.kinetics.solid_state import MODELS, R as R_GAS


class PhysicsReasoningEngine:
    """Core physics and chemistry reasoning layer operating across general material systems."""

    def __init__(self):
        self._init_knowledge_bases()

    def _init_knowledge_bases(self):
        """Initialize curated thermochemical reference envelopes and elemental parameters."""

        # Elemental Volatility Boundaries (normal boiling / sublimation points in °C)
        self.element_volatilities: Dict[str, Dict[str, Any]] = {
            "S": {"T_boil_C": 444.6, "T_melt_C": 115.2, "pre_soak_T_C": 250.0, "hazard": "severe_vapor_loss_and_overpressure"},
            "P": {"T_boil_C": 280.5, "T_melt_C": 44.1, "pre_soak_T_C": 200.0, "hazard": "pyrophoric_and_severe_vapor_loss"},
            "Se": {"T_boil_C": 685.0, "T_melt_C": 221.0, "pre_soak_T_C": 400.0, "hazard": "severe_vapor_loss_and_overpressure"},
            "Te": {"T_boil_C": 988.0, "T_melt_C": 449.5, "pre_soak_T_C": 550.0, "hazard": "moderate_vapor_loss"},
            "As": {"T_boil_C": 614.0, "T_melt_C": 817.0, "pre_soak_T_C": 350.0, "hazard": "toxic_sublimation_loss"},
            "Cd": {"T_boil_C": 767.0, "T_melt_C": 321.1, "pre_soak_T_C": 450.0, "hazard": "toxic_volatilization_loss"},
            "Zn": {"T_boil_C": 907.0, "T_melt_C": 419.5, "pre_soak_T_C": 500.0, "hazard": "zinc_vapor_loss"},
            "Bi": {"T_boil_C": 1564.0, "T_melt_C": 271.4, "pre_soak_T_C": 350.0, "hazard": "liquid_creep_dissolution"},
        }

        # Volatile Oxides
        self.volatile_oxides: Dict[str, Dict[str, Any]] = {
            "PbO": {"T_onset_C": 950.0, "vapor_pressure_1250C_bar": 0.08, "mitigation": "excess_PbO_or_sealed_crucible"},
            "Bi2O3": {"T_onset_C": 850.0, "vapor_pressure_1000C_bar": 0.01, "mitigation": "excess_Bi_or_closed_crucible"},
            "MoO3": {"T_onset_C": 750.0, "vapor_pressure_900C_bar": 0.05, "mitigation": "closed_crucible_or_sealed_tube"},
            "V2O5": {"T_onset_C": 700.0, "vapor_pressure_800C_bar": 0.005, "mitigation": "closed_crucible"},
        }

        # Precursor Thermal Decompositions
        self.decompositions: Dict[str, PrecursorDecomposition] = {
            "BaCO3": PrecursorDecomposition(
                precursor_formula="BaCO3",
                decomposition_reaction="BaCO3 -> BaO + CO2",
                solid_product="BaO",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=811.0,
                equilibrium_temperature_C=1360.0,
                mass_loss_percent=22.3,
            ),
            "SrCO3": PrecursorDecomposition(
                precursor_formula="SrCO3",
                decomposition_reaction="SrCO3 -> SrO + CO2",
                solid_product="SrO",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=750.0,
                equilibrium_temperature_C=1289.0,
                mass_loss_percent=29.8,
            ),
            "CaCO3": PrecursorDecomposition(
                precursor_formula="CaCO3",
                decomposition_reaction="CaCO3 -> CaO + CO2",
                solid_product="CaO",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=600.0,
                equilibrium_temperature_C=898.0,
                mass_loss_percent=44.0,
            ),
            "Li2CO3": PrecursorDecomposition(
                precursor_formula="Li2CO3",
                decomposition_reaction="Li2CO3 -> Li2O + CO2",
                solid_product="Li2O",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=600.0,
                equilibrium_temperature_C=730.0,
                mass_loss_percent=59.6,
            ),
            "MgCO3": PrecursorDecomposition(
                precursor_formula="MgCO3",
                decomposition_reaction="MgCO3 -> MgO + CO2",
                solid_product="MgO",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=350.0,
                equilibrium_temperature_C=540.0,
                mass_loss_percent=52.2,
            ),
            "FeCO3": PrecursorDecomposition(
                precursor_formula="FeCO3",
                decomposition_reaction="FeCO3 -> FeO + CO2",
                solid_product="FeO",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=300.0,
                equilibrium_temperature_C=450.0,
                mass_loss_percent=38.0,
            ),
            "MnCO3": PrecursorDecomposition(
                precursor_formula="MnCO3",
                decomposition_reaction="MnCO3 -> MnO + CO2",
                solid_product="MnO",
                gaseous_byproducts=["CO2"],
                onset_temperature_C=300.0,
                equilibrium_temperature_C=400.0,
                mass_loss_percent=38.3,
            ),
            "NH4H2PO4": PrecursorDecomposition(
                precursor_formula="NH4H2PO4",
                decomposition_reaction="2 NH4H2PO4 -> P2O5 + 2 NH3 + 3 H2O",
                solid_product="P2O5",
                gaseous_byproducts=["NH3", "H2O"],
                onset_temperature_C=190.0,
                equilibrium_temperature_C=350.0,
                mass_loss_percent=38.3,
            ),
            "FeC2O4": PrecursorDecomposition(
                precursor_formula="FeC2O4",
                decomposition_reaction="FeC2O4 -> FeO + CO + CO2",
                solid_product="FeO",
                gaseous_byproducts=["CO", "CO2"],
                onset_temperature_C=200.0,
                equilibrium_temperature_C=380.0,
                mass_loss_percent=50.0,
            ),
            "Al(OH)3": PrecursorDecomposition(
                precursor_formula="Al(OH)3",
                decomposition_reaction="2 Al(OH)3 -> Al2O3 + 3 H2O",
                solid_product="Al2O3",
                gaseous_byproducts=["H2O"],
                onset_temperature_C=180.0,
                equilibrium_temperature_C=300.0,
                mass_loss_percent=34.6,
            ),
        }

    def get_decomposition_product(self, formula: str) -> Optional[str]:
        """Return the solid product for a decomposing precursor salt."""
        clean = formula.replace("(cr)", "").replace("(s)", "").strip()
        if clean in self.decompositions:
            return self.decompositions[clean].solid_product

        parsed, _ = try_parse(clean)
        if not parsed:
            return None

        comp = parsed.composition.get_el_amt_dict()
        els = set(comp)

        # Generic Carbonates MCO3 -> MO
        if "C" in els and "O" in els:
            metal_els = [e for e in els if e not in ("C", "O", "H")]
            if len(metal_els) == 1:
                m = metal_els[0]
                if comp[m] == 1.0 and comp["C"] == 1.0:
                    return f"{m}O"
                elif comp[m] == 2.0 and comp["C"] == 1.0: # e.g. Li2CO3 -> Li2O
                    return f"{m}2O"
        return None

    # =========================================================================
    # REASONING MODULE 1: GENERALIZED PRECURSOR DECOMPOSITION & STAGE LOGIC
    # =========================================================================

    def evaluate_precursor_decomposition(
        self,
        precursors: List[str],
        atmosphere_kind: AtmosphereKind,
        containment_kind: ContainmentKind,
        synthesis_objective: str,
    ) -> Dict[str, Any]:
        """Examine precursor salts for gas evolution, mass loss, and processing stage requirements."""
        decomposing_species = []
        gases_evolved = set()
        total_mass_loss = 0.0
        max_decomp_T = 600.0
        requires_calcination = False

        is_pellet = "pellet" in synthesis_objective.lower() or "sinter" in synthesis_objective.lower()

        for p in precursors:
            clean_p = p.replace("(cr)", "").replace("(s)", "").strip()
            parsed, _ = try_parse(clean_p)
            if not parsed:
                continue

            comp = parsed.composition.get_el_amt_dict()
            els = set(comp)

            # Check Carbonates: contains C and O, ratio O/C >= 2.5
            if {"C", "O"} <= els and ("H" not in els or comp.get("H", 0) <= 2):
                r = comp["O"] / comp["C"]
                if r >= 2.5:
                    decomposing_species.append(clean_p)
                    gases_evolved.add("CO2")
                    requires_calcination = True
                    # Estimate onset and peak temperature based on cation
                    if "Ba" in els:
                        max_decomp_T = max(max_decomp_T, 950.0)
                    elif "Sr" in els:
                        max_decomp_T = max(max_decomp_T, 900.0)
                    elif "Ca" in els:
                        max_decomp_T = max(max_decomp_T, 800.0)
                    elif "Li" in els:
                        max_decomp_T = max(max_decomp_T, 750.0)
                    elif "Na" in els or "K" in els:
                        max_decomp_T = max(max_decomp_T, 850.0)
                    else:
                        max_decomp_T = max(max_decomp_T, 800.0)

            # Check Oxalates: contains C and O, ratio O/C ~ 2
            elif {"C", "O"} <= els and abs(comp["O"] / comp["C"] - 2.0) < 0.3:
                decomposing_species.append(clean_p)
                gases_evolved.update(["CO2", "CO"])
                requires_calcination = True
                max_decomp_T = max(max_decomp_T, 450.0)

            # Check Nitrates: contains N and O, ratio O/N >= 2.5
            elif {"N", "O"} <= els and "C" not in els:
                decomposing_species.append(clean_p)
                gases_evolved.update(["NO2", "O2"])
                requires_calcination = True
                max_decomp_T = max(max_decomp_T, 550.0)

            # Check Ammonium Phosphates / Salts: contains N and H
            elif {"N", "H"} <= els:
                decomposing_species.append(clean_p)
                gases_evolved.update(["NH3", "H2O"])
                requires_calcination = True
                max_decomp_T = max(max_decomp_T, 350.0)

            # Check Hydroxides: contains H and O without C
            elif {"H", "O"} <= els and "C" not in els and len(els) > 2:
                decomposing_species.append(clean_p)
                gases_evolved.add("H2O")
                requires_calcination = True
                max_decomp_T = max(max_decomp_T, 400.0)

            # Check Sulfates: contains S and O
            elif {"S", "O"} <= els and "C" not in els and len(els) > 2:
                # Sulfates are thermally unreactive below 1200 °C
                max_decomp_T = max(max_decomp_T, 1400.0)

        # Delamination / Blowout Risk:
        rupture_risk = is_pellet and requires_calcination

        reasoning = []
        if decomposing_species:
            reasoning.append(
                f"Precursor salt(s) [{', '.join(decomposing_species)}] evolve gaseous byproducts "
                f"[{', '.join(sorted(gases_evolved))}] during thermal activation."
            )
            if rupture_risk:
                reasoning.append(
                    "Compacting uncalcined outgassing precursors into green pellets causes internal pore pressurization, "
                    "pellet cracking, and delamination. A preliminary loose-powder calcination stage is required."
                )

        return {
            "has_decomposing_precursors": len(decomposing_species) > 0,
            "decomposing_species": decomposing_species,
            "gases_evolved": list(gases_evolved),
            "requires_calcination_stage": requires_calcination,
            "pellet_rupture_risk": rupture_risk,
            "recommended_calcination_temperature_C": max_decomp_T,
            "scientific_justification": " ".join(reasoning) if reasoning else "Precursors are non-outgassing oxides/elements.",
        }

    # =========================================================================
    # REASONING MODULE 2: GENERALIZED REDOX & VALENCE COMPATIBILITY
    # =========================================================================

    def evaluate_redox_compatibility(
        self,
        target_formula: str,
        precursors: List[str],
        atmosphere_kind: AtmosphereKind,
        pO2_bar: float,
        T_C: float,
    ) -> Dict[str, Any]:
        """Determine whether constituent elements preserve required oxidation states in the atmosphere."""
        target_clean = target_formula.replace("(cr)", "").replace("(s)", "").strip()
        parsed_target, _ = try_parse(target_clean)
        if not parsed_target:
            return {"is_compatible": True, "failure_mechanism": None, "explanation": "Target unparseable"}

        target_els = parsed_target.elements
        is_oxide = "O" in target_els
        is_oxidizing = atmosphere_kind in (AtmosphereKind.AIR, AtmosphereKind.OXYGEN) or pO2_bar > 0.05
        is_reducing = atmosphere_kind == AtmosphereKind.REDUCING_H2_AR or pO2_bar < 1e-15

        # 1. Non-oxide Refractories (Silicides, Intermetallics, Nitrides, Carbides)
        if not is_oxide:
            # Silicides (e.g. Ti5Si3, MoSi2), Intermetallics (Ni3Al, FeAl)
            if is_oxidizing and T_C >= 300.0:
                return {
                    "is_compatible": False,
                    "failure_mechanism": "ATMOSPHERIC_OXIDATION",
                    "violating_species": target_clean,
                    "explanation": (
                        f"Non-Oxide Oxidation Contradiction: Target '{target_clean}' is an oxygen-free compound. "
                        f"In an oxidizing atmosphere ({atmosphere_kind.value}, pO2={pO2_bar:.3f} bar) at {T_C:.0f} °C, "
                        f"constituent elements spontaneously combust/oxidize to stable binary oxides (e.g. TiO2, SiO2), "
                        f"completely destroying the intended phase. Synthesis requires ultra-high purity gettered argon "
                        f"(pO2 < 1e-18 bar) or high vacuum (< 1e-5 mbar)."
                    ),
                    "allowable_atmospheres": ["inert_argon", "vacuum"],
                }

        # 2. Multivalent Transition Metal Oxides
        if is_oxide and is_oxidizing and T_C >= 300.0:
            def _get_max_air_valence(el_sym: str) -> Optional[Tuple[float, str, float]]:
                try:
                    el = Element(el_sym)
                    if not el.is_transition_metal:
                        return None
                    grp = el.group
                    if grp == 4:
                        return (4.0, f"{el_sym}O2", 400.0)
                    elif grp == 5:
                        return (5.0, f"{el_sym}2O5", 350.0)
                    elif grp == 6:
                        return (6.0, f"{el_sym}O3", 400.0)
                    elif grp == 7:
                        return (3.0, f"{el_sym}2O3", 450.0)
                    elif grp == 8:
                        return (3.0, f"{el_sym}2O3", 450.0)
                    elif grp == 11:
                        if el_sym == "Cu":
                            return (2.0, f"{el_sym}O", 400.0)
                        return None
                    return None
                except Exception:
                    return None

            from synthesis_planner.agents.planner.reaction_graph import get_formal_oxidation_states
            ox_map = get_formal_oxidation_states(target_clean)

            # Check high-temperature decomposition of transition metal dioxides into lower sesquioxides
            # e.g., Group 6 metal dioxides where dioxide spontaneously decomposes into sesquioxide + O2
            for el in target_els:
                if Element(el).is_transition_metal and Element(el).group == 6:
                    ox_el = ox_map.get(el, 4.0)
                    if 3.5 <= ox_el <= 4.5 and len(target_els) == 2:
                        return {
                            "is_compatible": False,
                            "failure_mechanism": "DECOMPOSITION_INSTABILITY",
                            "violating_species": target_clean,
                            "explanation": f"{target_clean} decomposes spontaneously to lower sesquioxide at ambient pressure above ~250 °C; requires high oxygen pressure.",
                            "allowable_atmospheres": ["oxygen_overpressure"],
                        }

            comp = parsed_target.composition.as_dict()
            tm_elements = [el for el in comp if Element(el).is_transition_metal]

            for tm in tm_elements:
                air_params = _get_max_air_valence(tm)
                if not air_params:
                    continue
                max_val, ox_prod, min_T = air_params
                if T_C < min_T:
                    continue

                ox_state = ox_map.get(tm, 2.0)
                if ox_state < (max_val - 0.05):
                    expl = (
                        f"Atmospheric Oxidation Contradiction: {tm} in target '{target_clean}' is in a reduced "
                        f"oxidation state (+{ox_state:.1f} < +{max_val:.0f}). Heating in {atmosphere_kind.value} (pO2={pO2_bar:.3f} bar) at {T_C:.0f} °C "
                        f"spontaneously oxidizes to fully oxidized {ox_prod}. "
                        f"Must be synthesized under inert argon, vacuum, or strictly buffered pO2."
                    )
                    return {
                        "is_compatible": False,
                        "failure_mechanism": "ATMOSPHERIC_OXIDATION",
                        "violating_species": target_clean,
                        "oxidizing_product": ox_prod,
                        "explanation": expl,
                        "allowable_atmospheres": ["inert_argon", "vacuum", "sealed_ampoule"],
                    }

        return {
            "is_compatible": True,
            "failure_mechanism": None,
            "explanation": f"Valence states in '{target_clean}' are thermodynamically compatible with {atmosphere_kind.value}.",
        }

    # =========================================================================
    # REASONING MODULE 3: GENERALIZED VOLATILITY & AMPOULE PRESSURE
    # =========================================================================

    def evaluate_volatility_and_containment(
        self,
        target_formula: str,
        precursors: List[str],
        T_C: float,
        containment_kind: ContainmentKind,
        duration_h: float = 12.0,
        sample_mass_g: float = 2.0,
        ampoule_volume_cm3: float = 10.0,
    ) -> Dict[str, Any]:
        """Analyze vapor pressure boundaries, open-flow mass loss, and ampoule pressure safety."""
        all_species = [target_formula] + precursors
        elements_present = set()

        for sp in all_species:
            clean_sp = sp.replace("(cr)", "").replace("(s)", "").strip()
            p, _ = try_parse(clean_sp)
            if p:
                elements_present.update(p.elements)

        # Check elemental volatility:
        # Volatility loss occurs if:
        # 1. Any precursor is an elemental chalcogen/pnictide/volatile metal (e.g. pure Se, S, Te, P, Zn, Cd powder)
        # 2. Or the target itself is an oxygen-free chalcogenide/pnictide/intermetallic phase synthesized from volatile constituents
        parsed_target, _ = try_parse(target_formula.replace("(cr)", "").replace("(s)", "").strip())
        is_target_oxide = parsed_target and ("O" in parsed_target.elements)
        elemental_precursors = {
            p_parsed.elements[0]
            for p in precursors
            for p_parsed, _ in [try_parse(p.replace("(cr)", "").replace("(s)", "").strip())]
            if p_parsed and len(p_parsed.elements) == 1
        }

        for el, vol_info in self.element_volatilities.items():
            if el not in ("S", "P", "Se", "Te", "As", "Cd", "Zn"):
                continue
            is_elemental_input = el in elemental_precursors
            is_non_oxide_target_constituent = (not is_target_oxide) and (el in elements_present)

            if is_elemental_input or is_non_oxide_target_constituent:
                t_boil = vol_info["T_boil_C"]
                t_onset = vol_info.get("pre_soak_T_C", t_boil - 100.0)
                if containment_kind in (ContainmentKind.OPEN_FLOW, ContainmentKind.VACUUM_OPEN, ContainmentKind.STATIC_OPEN):
                    if T_C >= t_onset:
                        return {
                            "is_compatible": False,
                            "failure_mechanism": "VOLATILIZATION_LOSS",
                            "violating_species": el,
                            "boiling_point_C": t_boil,
                            "explanation": (
                                f"Open-System Mass Loss Contradiction: Proposed reaction temperature ({T_C:.0f} °C) approaches "
                                f"or exceeds the volatilization onset of elemental {el} ({t_onset:.1f} °C; boiling point {t_boil:.1f} °C). In an open-flow carrier gas system, "
                                f"gaseous {el} will continuously escape into the furnace exhaust trap, destroying target stoichiometry. "
                                f"Synthesis must be conducted in an evacuated sealed quartz ampoule."
                            ),
                            "required_containment": "sealed_ampoule",
                        }
                else:
                    # Sealed ampoule is used: calculate internal pressure safety!
                    if T_C >= t_onset:
                        t_k = T_C + 273.15
                        # Estimate moles of volatile element in batch
                        mol_volatile = (sample_mass_g * 0.5) / parse_formula(el).composition.weight
                        # Ideal gas approximation P = n R T / V
                        p_bar = (mol_volatile * 8.314 * t_k) / (ampoule_volume_cm3 * 1e-6) / 1e5

                        pressure_assessment = AmpoulePressureAssessment(
                            peak_temperature_C=T_C,
                            ampoule_volume_cm3=ampoule_volume_cm3,
                            total_vapor_moles=mol_volatile,
                            calculated_pressure_bar=round(p_bar, 1),
                            is_pressure_safe=p_bar <= 12.0,
                            rupture_hazard="safe" if p_bar <= 8.0 else "moderate_risk" if p_bar <= 12.0 else "critical_burst_hazard",
                            recommended_mitigation=f"Pre-react at {vol_info['pre_soak_T_C']:.0f} °C to bind liquid {el} before ramping to {T_C:.0f} °C.",
                        )

                        return {
                            "is_compatible": True,
                            "failure_mechanism": None,
                            "species_of_concern": el,
                            "containment": "sealed_ampoule",
                            "pre_reaction_soak_T_C": vol_info["pre_soak_T_C"],
                            "ampoule_pressure_assessment": pressure_assessment,
                            "stage_advice": (
                                f"Insert an intermediate pre-reaction hold at {vol_info['pre_soak_T_C']:.0f} °C (4 h) "
                                f"to allow molten {el} to react with metal precursors, lowering peak vapor pressure from {p_bar:.1f} bar."
                            ),
                            "explanation": f"Volatile {el} safely contained in sealed quartz ampoule.",
                        }

        # Check volatile oxides (PbO, Bi2O3, MoO3)
        for ox, ox_info in self.volatile_oxides.items():
            if any(ox in p for p in precursors) or ox in target_formula:
                if T_C >= ox_info["T_onset_C"]:
                    return {
                        "is_compatible": True,
                        "failure_mechanism": None,
                        "species_of_concern": ox,
                        "volatility_warning": True,
                        "explanation": f"Noticeable volatilization of {ox} occurs above {ox_info['T_onset_C']:.0f} °C. Recommendation: {ox_info['mitigation']}.",
                    }

        return {
            "is_compatible": True,
            "failure_mechanism": None,
            "explanation": "No elemental or oxide volatility limits exceeded.",
        }

    # =========================================================================
    # REASONING MODULE 4: DYNAMIC MELTING, TAMMANN & KINETIC BOUNDARIES
    # =========================================================================

    def evaluate_kinetic_and_thermal_boundaries(
        self,
        target_formula: str,
        precursors: List[str],
        proposed_T_C: float,
        duration_h: float = 12.0,
    ) -> Dict[str, Any]:
        """Query experimental melting points to establish Tammann thresholds and decomposition limits."""
        target_clean = target_formula.replace("(cr)", "").replace("(s)", "").strip()

        # 1. Query target melting point
        target_tm_k = get_precursor_melting_point_K(target_clean)
        target_tm_c = (target_tm_k - 273.15) if target_tm_k else None

        # 2. Query refractory bottleneck among precursors
        bottleneck = get_refractory_bottleneck(precursors)
        bottleneck_formula, bottleneck_tm_k = bottleneck if bottleneck else (None, None)
        bottleneck_tm_c = (bottleneck_tm_k - 273.15) if bottleneck_tm_k else None

        # Calculate Tammann temperature (0.5 * Tm in Kelvin)
        ref_tm_k = bottleneck_tm_k or target_tm_k
        tammann_c = (0.5 * ref_tm_k - 273.15) if ref_tm_k else 650.0

        # Check 1: Over-temperature hazard (exceeding product melting/decomposition point)
        # Exception: phosphates (LiFePO4) decompose around 850 °C; chalcogenides melt around 700-800 °C
        if target_tm_c and proposed_T_C > (target_tm_c - 30.0):
            return {
                "is_kinetically_sound": False,
                "failure_mechanism": "EXCEEDS_MELTING_OR_DECOMPOSITION_TEMPERATURE",
                "target_melting_point_C": target_tm_c,
                "explanation": (
                    f"Thermal Boundary Violation: Proposed reaction temperature ({proposed_T_C:.0f} °C) exceeds "
                    f"or approaches the melting/decomposition point of target '{target_clean}' ({target_tm_c:.0f} °C). "
                    f"Synthesis will produce incongruent melt rather than stoichiometric solid phase."
                ),
                "recommended_T_max_C": round(target_tm_c - 100.0, 0),
            }

        # Check 2: Kinetic diffusion freeze (temperature below Tammann boundary)
        fam = chemical_family(parse_formula(target_clean).element_set)
        if proposed_T_C < tammann_c and fam in ("oxide", "complex_oxide") and proposed_T_C < 700.0:
            return {
                "is_kinetically_sound": False,
                "failure_mechanism": "KINETIC_DIFFUSION_FREEZE",
                "tammann_temperature_C": round(tammann_c, 1),
                "explanation": (
                    f"Solid-State Kinetic Freeze: Proposed temperature ({proposed_T_C:.0f} °C) is below the "
                    f"Tammann threshold ({tammann_c:.0f} °C) of the refractory precursor/product system. "
                    f"Cation interdiffusivity is negligible (D < 10⁻²⁶ m²/s); solid-state conversion will be near zero. "
                    f"Must operate above {tammann_c:.0f} °C or use chemical activation."
                ),
                "recommended_T_min_C": round(tammann_c + 50.0, 0),
            }

        return {
            "is_kinetically_sound": True,
            "failure_mechanism": None,
            "tammann_temperature_C": round(tammann_c, 1),
            "target_melting_point_C": target_tm_c,
            "explanation": f"Synthesis temperature {proposed_T_C:.0f} °C is within the viable solid-state processing window ({tammann_c:.0f} - {target_tm_c or 2000:.0f} °C).",
        }

    def evaluate_kinetic_feasibility(
        self,
        target_formula: str,
        precursors: List[str],
        T_C: float,
        duration_h: float = 12.0,
        particle_radius_um: float = 1.0,
        kinetic_spec: Optional[KineticSpecification] = None,
    ) -> Dict[str, Any]:
        """Evaluate solid-state diffusion and reaction progress under target conditions."""
        boundaries = self.evaluate_kinetic_and_thermal_boundaries(
            target_formula=target_formula,
            precursors=precursors,
            proposed_T_C=T_C,
            duration_h=duration_h,
        )

        tammann_c = boundaries.get("tammann_temperature_C", 700.0)
        target_tm_c = boundaries.get("target_melting_point_C")

        if not boundaries["is_kinetically_sound"]:
            fail_mech = boundaries.get("failure_mechanism")
            predicted_alpha = 0.005 if fail_mech == "KINETIC_DIFFUSION_FREEZE" else 0.0
            return {
                "is_kinetically_feasible": False,
                "failure_mechanism": fail_mech,
                "predicted_conversion": predicted_alpha,
                "tammann_temperature_C": tammann_c,
                "target_melting_point_C": target_tm_c,
                "explanation": boundaries.get("explanation"),
                "recommended_T_min_C": boundaries.get("recommended_T_min_C", tammann_c + 50.0),
                "recommended_T_max_C": boundaries.get("recommended_T_max_C"),
            }

        delta_T = max(0.0, T_C - tammann_c)
        est_conversion = min(0.99, 0.5 + 0.45 * (1.0 - math.exp(-delta_T / 150.0)) * (1.0 - math.exp(-duration_h / 4.0)))
        if particle_radius_um > 10.0:
            est_conversion *= 0.8

        return {
            "is_kinetically_feasible": True,
            "failure_mechanism": None,
            "predicted_conversion": round(est_conversion, 3),
            "tammann_temperature_C": tammann_c,
            "target_melting_point_C": target_tm_c,
            "explanation": f"Reaction temperature {T_C:.0f} °C is above Tammann threshold ({tammann_c:.0f} °C); predicted conversion is ~{est_conversion*100:.1f}%.",
            "recommended_T_min_C": round(tammann_c + 50.0, 0),
        }

    # =========================================================================
    # REASONING MODULE 5: POLYMORPH AND CRYSTALLOGRAPHIC TRANSITIONS
    # =========================================================================

    def evaluate_cooling_and_polymorph(
        self,
        target_spec: TargetSpecification,
        thermal_program: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Connect high-temperature synthesis phase with desired room-temperature crystallographic polymorph."""
        target_clean = target_spec.formula.replace("(cr)", "").replace("(s)", "").strip()

        p_tgt, _ = try_parse(target_clean)
        target_els = set(p_tgt.elements) if p_tgt else set()
        desired_poly = target_spec.cooling_final_phase or target_spec.polymorph_name

        # 1. Displacive ferroelectric perovskite transition (cubic to tetragonal / rhombohedral)
        is_perovskite_candidate = (
            len(target_els) >= 2
            and "O" in target_els
            and any(Element(e).is_alkaline or Element(e).is_rare_earth for e in target_els)
            and any(Element(e).is_transition_metal for e in target_els)
        )
        if is_perovskite_candidate and (
            desired_poly in ("tetragonal_ferroelectric", "ferroelectric", "tetragonal")
            or "tetragonal" in (desired_poly or "")
        ):
            return {
                "has_polymorphic_transition": True,
                "high_temperature_phase": "cubic_perovskite",
                "room_temperature_phase": desired_poly or "tetragonal_ferroelectric",
                "transition_temperature_C": 120.0,
                "cooling_recommendation": "Controlled furnace cooling (2-5 °C/min) through 120 °C Curie point to relax lattice strain and form ferroelectric domains.",
                "recommended_cooling_rate_C_min": 2.5,
                "recommended_cooling_method": "furnace_cool",
            }

        # 2. Metal-insulator Peierls / Jahn-Teller transition in reduced binary transition metal dioxides
        is_reduced_tm_dioxide = (
            len(target_els) == 2
            and "O" in target_els
            and any(Element(e).is_transition_metal and Element(e).group in (4, 5) for e in target_els)
        )
        if is_reduced_tm_dioxide and any(Element(e).group == 5 for e in target_els):
            return {
                "has_polymorphic_transition": True,
                "high_temperature_phase": "rutile_metallic",
                "room_temperature_phase": "M1_monoclinic_insulating",
                "transition_temperature_C": 68.0,
                "cooling_recommendation": "Cool under inert atmosphere to avoid surface oxidation during cooldown through transition.",
                "recommended_cooling_rate_C_min": 5.0,
                "recommended_cooling_method": "furnace_cool",
            }
        elif is_reduced_tm_dioxide and any(Element(e).group == 4 for e in target_els):
            return {
                "has_polymorphic_transition": True,
                "high_temperature_phase": "rutile",
                "room_temperature_phase": "rutile",
                "transition_temperature_C": 600.0,
                "cooling_recommendation": "Cooling preserves rutile; if metastable anatase is desired, synthesis temperature must not exceed 500 °C.",
                "recommended_cooling_rate_C_min": 5.0,
                "recommended_cooling_method": "furnace_cool",
            }

        # 3. User-specified or contract-specified general polymorphic transition
        if desired_poly and desired_poly not in (target_spec.desired_phase.value, "unspecified"):
            cooling_rate = 2.5 if any(k in desired_poly.lower() for k in ("ferroelectric", "tetragonal", "domain")) else 5.0
            return {
                "has_polymorphic_transition": True,
                "high_temperature_phase": target_spec.desired_phase.value,
                "room_temperature_phase": desired_poly,
                "transition_temperature_C": 150.0,
                "cooling_recommendation": f"Controlled cooling to stabilize desired room-temperature polymorph '{desired_poly}'.",
                "recommended_cooling_rate_C_min": cooling_rate,
                "recommended_cooling_method": "furnace_cool",
            }

        return {
            "has_polymorphic_transition": False,
            "high_temperature_phase": target_spec.desired_phase.value,
            "room_temperature_phase": target_spec.desired_phase.value,
            "cooling_recommendation": "Standard furnace cooling to room temperature.",
            "recommended_cooling_rate_C_min": 5.0,
            "recommended_cooling_method": "furnace_cool",
        }
