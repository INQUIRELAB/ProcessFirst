"""Chemically Conditioned Thermal Scheduling.

Couples statistical XGBoost condition predictions with physical and chemical reasoning:
- Precursor decomposition and gas evolution.
- Phase formation and intermediate reaction staging.
- Atmosphere-dependent redox stability.
- Melting, volatility, and ampoule pressure containment.
- Kinetic transport limitations.
- Final-phase preservation during cooling.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ContainmentKind,
    ProcessingStage,
    ProcessingStageKind,
    ProductForm,
    ScientificSynthesisContract,
    ThermalProgramSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.chem.formula import try_parse
from pymatgen.core import Element
from synthesis_planner.models.conditions.features import reaction_features
from synthesis_planner.physics.kinetics.melting_points import (
    get_precursor_melting_point_K,
    get_refractory_bottleneck,
)

log = logging.getLogger(__name__)


class ChemicallyConditionedScheduler:
    """Couples statistical condition models with chemical and physical reasoning."""

    def __init__(self, resources: Resources, reasoning_engine: PhysicsReasoningEngine):
        self.resources = resources
        self.reasoning = reasoning_engine

    def build_thermal_schedule(
        self,
        contract: ScientificSynthesisContract,
        precursors: List[str],
    ) -> ThermalProgramSpecification:
        """Construct a complete multistep thermal schedule conditioned on chemistry."""
        target = contract.target.formula
        atm = contract.environment.atmosphere
        cont = contract.environment.containment
        objective = contract.target.synthesis_objective

        # Step 1: Query Baseline Statistical Condition Model (XGBoost)
        base_T_C, base_time_h = self._predict_baseline_conditions(target, precursors)

        # Step 2: Evaluate Precursor Decomposition Requirements
        dec_info = self.reasoning.evaluate_precursor_decomposition(precursors, atm, cont, objective)

        # Step 3: Evaluate Volatility and Ampoule Pre-Reaction Requirements
        vol_info = self.reasoning.evaluate_volatility_and_containment(target, precursors, base_T_C, cont)

        # Step 4: Evaluate Cooling and Polymorphic Transition Requirements
        cool_info = self.reasoning.evaluate_cooling_and_polymorph(contract.target, None)

        # Step 5: Construct Multistep Program
        stages: List[ProcessingStage] = []

        # --- A. Volatile / Liquid Chalcogen Pre-Reaction Soak (if needed) ---
        if vol_info.get("stage_advice") and cont == ContainmentKind.SEALED_AMPOULE:
            soak_T = vol_info.get("pre_reaction_soak_T_C", 400.0)
            stages.append(ProcessingStage(
                stage_name="pre_reaction_soak",
                stage_kind=ProcessingStageKind.SYNTHESIS_REACTION,
                temperature_C=soak_T,
                duration_h=4.0,
                heating_rate_C_min=2.0,
                atmosphere=atm,
                containment=cont,
                purpose="Low-temperature soak to consume molten/volatile chalcogen before peak vapor pressure ramp",
                is_predicted=True,
            ))

        # --- B. Loose-Powder Calcination Stage (if decomposing salts) ---
        if dec_info["has_decomposing_precursors"] and dec_info["requires_calcination_stage"]:
            calc_T = dec_info.get("recommended_calcination_temperature_C", 950.0)
            stages.append(ProcessingStage(
                stage_name="calcination",
                stage_kind=ProcessingStageKind.CALCINATION,
                temperature_C=calc_T,
                duration_h=10.0,
                heating_rate_C_min=5.0,
                atmosphere=atm,
                containment=ContainmentKind.OPEN_FLOW,
                purpose="Loose-powder calcination to vent CO2/NOx gas and initiate intermediate phase nucleation",
                is_predicted=True,
            ))

        # --- C. Primary Reaction / Sintering Stage ---
        pform = contract.target.product_form
        is_thin_film = (
            pform in (ProductForm.THIN_FILM, ProductForm.COATING)
            or "film" in objective.lower()
            or "coating" in objective.lower()
        )
        is_pellet = (
            pform in (ProductForm.DENSE_PELLET, ProductForm.PELLET)
            or "pellet" in objective.lower()
            or "sinter" in objective.lower()
        )

        primary_T = base_T_C
        primary_h = base_time_h

        p_target_sched, _ = try_parse(target)
        target_elements = set(p_target_sched.elements) if p_target_sched else set()

        if is_thin_film:
            primary_kind = ProcessingStageKind.SYNTHESIS_REACTION
            primary_name = "film_crystallization_anneal"
            # For thin films, substrate thermal tolerance (soda lime glass ~550 °C) and thin diffusion length bound T and time
            primary_T = min(base_T_C, 550.0)
            has_chalcogen = any(Element(e).group == 16 and e != "O" for e in target_elements)
            has_acetate_precs = any("CH3COO" in p or "acetate" in p.lower() for p in precursors)
            if any("SC(" in p or "Cl" in p for p in precursors):
                primary_T = 350.0  # spray pyrolysis / sol-gel low-temperature decomposition
                primary_h = 1.0
            elif has_chalcogen and has_acetate_precs:
                primary_T = 530.0  # solution-deposited chalcogenide sulfurization/selenization temperature
                primary_h = 0.5
            else:
                primary_h = min(base_time_h, 2.0)
            purpose_text = "Substrate-bounded thermal annealing and crystallization of deposited thin film"
        elif is_pellet:
            primary_kind = ProcessingStageKind.SINTERING
            primary_name = "sintering"
            # Apply ceramic temperature floor for dense sintering of refractory titanates/zirconates/niobates
            if primary_T < 1200.0:
                bottleneck = get_refractory_bottleneck(precursors)
                ref_mp = bottleneck[1] if bottleneck else 0.0
                has_heavy_group5 = any(Element(e).group == 5 and Element(e).row >= 5 for e in target_elements)
                has_refractory_metal = any(
                    Element(e).is_alkaline or (Element(e).group == 4 and Element(e).is_transition_metal)
                    for e in target_elements
                )
                if has_heavy_group5:
                    primary_T = 1260.0  # Refractory niobate/tantalate liquid-phase assisted sintering
                    primary_h = 3.0
                elif ref_mp >= 2000.0 or has_refractory_metal:
                    primary_T = 1350.0  # Standard refractory ceramic densification floor (Tammann lattice diffusion)
            purpose_text = "High-temperature solid-state ceramic sintering to achieve target density and grain coalescence"
        else:
            # Powder synthesis (loose reaction/calcination)
            primary_kind = ProcessingStageKind.SYNTHESIS_REACTION
            primary_name = "powder_calcination" if dec_info["has_decomposing_precursors"] else "synthesis_reaction"
            # Prevent volatile alkali outgassing in open powder bed
            has_alkali = any(Element(e).is_alkali for e in target_elements)
            has_volatile_refractory = any(
                Element(e).group in (5, 6) and Element(e).is_transition_metal for e in target_elements
            )
            if has_alkali and has_volatile_refractory:
                primary_T = min(primary_T, 850.0)  # Prevent alkali volatilization in open loose powder
                primary_h = 4.0
            purpose_text = "Solid-state reaction to form phase-pure polycrystalline powder without ceramic densification"

        # Bound by target melting / decomposition temperature
        target_clean = target.replace("(cr)", "").replace("(s)", "").strip()
        target_tm_k = get_precursor_melting_point_K(target_clean)
        if target_tm_k:
            target_tm_c = target_tm_k - 273.15
            if primary_T > (target_tm_c - 50.0):
                primary_T = max(300.0, target_tm_c - 100.0)

        # Cap at equipment maximum limit
        unconstrained_T = primary_T
        exceeds_limit = False
        if primary_T > contract.equipment.max_temperature_C:
            exceeds_limit = True
            primary_T = contract.equipment.max_temperature_C

        stages.append(ProcessingStage(
            stage_name=primary_name,
            stage_kind=primary_kind,
            temperature_C=primary_T,
            duration_h=primary_h,
            heating_rate_C_min=5.0,
            atmosphere=atm,
            containment=cont,
            purpose=purpose_text,
            is_predicted=True,
        ))

        # --- D. Controlled Cooling Stage ---
        stages.append(ProcessingStage(
            stage_name="controlled_cooling",
            stage_kind=ProcessingStageKind.COOLING,
            temperature_C=25.0,
            cooling_rate_C_min=cool_info["recommended_cooling_rate_C_min"],
            atmosphere=atm,
            containment=cont,
            purpose=cool_info["cooling_recommendation"],
            is_predicted=True,
        ))

        return ThermalProgramSpecification(
            mode="PRESCRIBED",
            primary_temperature_C=primary_T,
            soak_duration_h=base_time_h,
            stages=stages,
            cooling_method=cool_info["recommended_cooling_method"],
            cooling_rate_C_min=cool_info["recommended_cooling_rate_C_min"],
            exceeds_equipment_limit=exceeds_limit,
            unconstrained_primary_temperature_C=unconstrained_T,
        )

    def _predict_baseline_conditions(
        self,
        target: str,
        precursors: List[str],
    ) -> Tuple[float, float]:
        """Query statistical condition models for initial temperature and dwell estimates."""
        try:
            cond_dict = self.resources.conditions
            feats = reaction_features(target, tuple(precursors))

            # Temperature prediction (median quantile)
            if "max_heating_T_C" in cond_dict:
                q_t, _ = cond_dict["max_heating_T_C"].predict(feats[np.newaxis, :])
                pred_T = float(q_t[0, 1])
            else:
                pred_T = 950.0

            # Duration prediction (log10 hours median quantile)
            if "log10_max_heating_time_h" in cond_dict:
                q_h, _ = cond_dict["log10_max_heating_time_h"].predict(feats[np.newaxis, :])
                pred_h = float(10.0 ** q_h[0, 1])
            else:
                pred_h = 12.0

            return round(pred_T, 1), round(pred_h, 1)
        except Exception as e:
            log.warning("Statistical condition predictor fallback: %s", e)
            # Safe default fallback for solid-state reactions
            return 900.0, 12.0
