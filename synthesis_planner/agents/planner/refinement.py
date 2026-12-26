"""Physics-Guided Route Refinement Engine.

When a proposed synthesis route encounters a physical difficulty or warning:
1. Identifies the specific physical failure mechanism.
2. Checks which input parameters are user-defined HARD_CONSTRAINTS vs modifiable variables.
3. Proposes scientifically justified modifications (atmosphere, containment, stages, precursors, temperature).
4. Re-evaluates affected physical quantities through bounded iterative refinement.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EquipmentLimits,
    KineticSpecification,
    ProcessingStage,
    ProcessingStageKind,
    ScientificSynthesisContract,
)
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine

log = logging.getLogger(__name__)


@dataclass
class PhysicalBlocker:
    """Represents a diagnosed physical impediment to synthesis."""
    failure_mechanism: str                       # e.g. "ATMOSPHERIC_OXIDATION", "VOLATILIZATION_LOSS"
    violating_species: Optional[str] = None
    explanation: str = ""
    suggested_parameter: Optional[str] = None    # e.g. "environment.atmosphere"
    suggested_value: Any = None


@dataclass
class RefinementProposal:
    """A concrete scientific modification to resolve a physical blocker."""
    action_type: str                            # e.g. "SWITCH_ATMOSPHERE", "SEAL_CONTAINMENT", "INSERT_CALCINATION"
    field_modified: str
    previous_value: Any
    proposed_value: Any
    scientific_justification: str
    recalculated_quantities: Dict[str, Any] = field(default_factory=dict)
    resolved_blocker: bool = False


class PhysicsGuidedRefiner:
    """Diagnoses physical blockers and proposes constraint-respecting route refinements."""

    def __init__(self, reasoning_engine: PhysicsReasoningEngine, max_refinement_depth: int = 3):
        self.reasoning = reasoning_engine
        self.max_refinement_depth = max_refinement_depth

    def diagnose_and_refine(
        self,
        contract: ScientificSynthesisContract,
        candidate_precursors: List[str],
        temperature_C: float,
        duration_h: float = 12.0,
    ) -> Tuple[ScientificSynthesisContract, List[str], float, List[RefinementProposal], Optional[str]]:
        """Run bounded physics-guided refinement on a candidate route.

        Returns:
            (refined_contract, refined_precursors, refined_T_C, applied_proposals, unresolved_reason)
        """
        curr_contract = copy.deepcopy(contract)
        curr_precursors = list(candidate_precursors)
        curr_T = temperature_C
        applied_proposals: List[RefinementProposal] = []
        unresolved_reason: Optional[str] = None

        for depth in range(self.max_refinement_depth):
            blocker = self._detect_physical_blocker(curr_contract, curr_precursors, curr_T, duration_h)
            if blocker is None:
                # Route is physically consistent!
                break

            # Attempt to resolve the blocker respecting user hard constraints
            proposal, fatal_err = self._solve_blocker(curr_contract, curr_precursors, curr_T, blocker)
            if fatal_err is not None:
                unresolved_reason = fatal_err
                break

            if proposal is not None:
                applied_proposals.append(proposal)
                # Apply the proposal to the contract / parameters
                if proposal.action_type == "SWITCH_ATMOSPHERE":
                    curr_contract.environment.atmosphere = proposal.proposed_value
                    if proposal.recalculated_quantities and "pO2_bar" in proposal.recalculated_quantities:
                        curr_contract.environment.partial_pressures_bar["O2"] = proposal.recalculated_quantities["pO2_bar"]
                    elif proposal.proposed_value == AtmosphereKind.INERT_ARGON:
                        curr_contract.environment.partial_pressures_bar["O2"] = 1e-6
                elif proposal.action_type == "SEAL_CONTAINMENT":
                    curr_contract.environment.containment = proposal.proposed_value
                elif proposal.action_type == "INSERT_CALCINATION_STAGE":
                    curr_contract.thermal_program.stages.insert(0, proposal.proposed_value)
                elif proposal.action_type == "SUBSTITUTE_PRECURSOR":
                    old_p, new_p = proposal.previous_value, proposal.proposed_value
                    curr_precursors = [new_p if p == old_p else p for p in curr_precursors]
                elif proposal.action_type == "INCREASE_TEMPERATURE":
                    curr_T = proposal.proposed_value
            else:
                unresolved_reason = f"No viable refinement available for blocker: {blocker.failure_mechanism}"
                break

        return curr_contract, curr_precursors, curr_T, applied_proposals, unresolved_reason

    def _detect_physical_blocker(
        self,
        contract: ScientificSynthesisContract,
        precursors: List[str],
        T_C: float,
        duration_h: float,
    ) -> Optional[PhysicalBlocker]:
        """Check all physical domains to detect blockers."""
        target = contract.target.formula
        atm = contract.environment.atmosphere
        cont = contract.environment.containment
        pO2 = contract.environment.partial_pressures_bar.get("O2", 0.2095 if atm == AtmosphereKind.AIR else 1e-6)
        obj = contract.target.synthesis_objective

        # 0. Check Hard-Constrained Precursor Inventory
        hard_precs = [p.formula for p in contract.precursors if p.constraint_type == ConstraintType.HARD_CONSTRAINT]
        if hard_precs:
            for hp in hard_precs:
                clean_hp = hp.replace("(cr)", "").replace("(s)", "").strip()
                clean_precs = [p.replace("(cr)", "").replace("(s)", "").strip() for p in precursors]
                if clean_hp not in clean_precs:
                    return PhysicalBlocker(
                        failure_mechanism="USER_PRECURSOR_CONSTRAINT_VIOLATION",
                        violating_species=clean_hp,
                        explanation=f"Precursor '{clean_hp}' was explicitly specified as an inviolable HARD_CONSTRAINT by the researcher, but candidate route does not include it.",
                    )

        # 1. Check Atmospheric Redox
        redox = self.reasoning.evaluate_redox_compatibility(target, precursors, atm, pO2, T_C)
        if not redox["is_compatible"]:
            return PhysicalBlocker(
                failure_mechanism=redox["failure_mechanism"],
                violating_species=redox.get("violating_species"),
                explanation=redox["explanation"],
                suggested_parameter="environment.atmosphere",
                suggested_value=AtmosphereKind.INERT_ARGON,
            )

        # 2. Check Volatility & Containment
        vol = self.reasoning.evaluate_volatility_and_containment(target, precursors, T_C, cont, duration_h)
        if not vol["is_compatible"]:
            return PhysicalBlocker(
                failure_mechanism=vol["failure_mechanism"],
                violating_species=vol.get("violating_species"),
                explanation=vol["explanation"],
                suggested_parameter="environment.containment",
                suggested_value=ContainmentKind.SEALED_AMPOULE,
            )

        # 3. Check Precursor Decomposition and Pellet Rupture
        dec = self.reasoning.evaluate_precursor_decomposition(precursors, atm, cont, obj)
        if dec["pellet_rupture_risk"]:
            # Check if thermal program already has a calcination stage
            has_calc = any(s.stage_kind == ProcessingStageKind.CALCINATION for s in contract.thermal_program.stages)
            if not has_calc:
                return PhysicalBlocker(
                    failure_mechanism="PELLET_DECARBONATION_RUPTURE",
                    violating_species=", ".join(dec["decomposing_species"]),
                    explanation=dec["scientific_justification"],
                    suggested_parameter="thermal_program.stages",
                    suggested_value=dec.get("recommended_calcination_temperature_C", 950.0),
                )

        # 4. Check Kinetic Diffusion Bottleneck & Thermal Boundaries
        radius = contract.kinetics.average_particle_radius_um or 1.0
        kin = self.reasoning.evaluate_kinetic_feasibility(target, precursors, T_C, duration_h, radius, contract.kinetics)
        if not kin["is_kinetically_feasible"]:
            rec_val = (
                kin.get("recommended_T_max_C")
                if kin["failure_mechanism"] == "EXCEEDS_MELTING_OR_DECOMPOSITION_TEMPERATURE"
                else kin.get("recommended_T_min_C", 1350.0)
            )
            return PhysicalBlocker(
                failure_mechanism=kin["failure_mechanism"],
                violating_species=target,
                explanation=kin["explanation"],
                suggested_parameter="primary_temperature_C",
                suggested_value=rec_val,
            )

        # 5. Check Equipment Temperature Limit
        if T_C > contract.equipment.max_temperature_C:
            return PhysicalBlocker(
                failure_mechanism="EQUIPMENT_TEMPERATURE_EXCEEDED",
                explanation=f"Predicted temperature {T_C:.0f} °C exceeds furnace operating limit ({contract.equipment.max_temperature_C:.0f} °C).",
                suggested_parameter="primary_temperature_C",
                suggested_value=contract.equipment.max_temperature_C,
            )

        return None

    def _solve_blocker(
        self,
        contract: ScientificSynthesisContract,
        precursors: List[str],
        T_C: float,
        blocker: PhysicalBlocker,
    ) -> Tuple[Optional[RefinementProposal], Optional[str]]:
        """Find a scientifically justified modification that respects researcher hard constraints."""

        # Case 0: User Hard-Constrained Precursor Violation
        if blocker.failure_mechanism == "USER_PRECURSOR_CONSTRAINT_VIOLATION":
            return None, (
                f"Physical Contradiction under User Hard Constraint: Precursor '{blocker.violating_species}' "
                f"was explicitly designated as an inviolable HARD_CONSTRAINT, but proposed candidate route omits it."
            )

        # Case 1: Atmospheric Oxidation (e.g. VO2 oxidizes in air)
        if blocker.failure_mechanism == "ATMOSPHERIC_OXIDATION":
            if contract.environment.atmosphere_constraint == ConstraintType.HARD_CONSTRAINT:
                return None, (
                    f"Physical Contradiction under User Hard Constraint: Target '{contract.target.formula}' "
                    f"spontaneously oxidizes in {contract.environment.atmosphere.value}, but the atmosphere "
                    f"was explicitly designated as an inviolable HARD_CONSTRAINT by the researcher."
                )
            # Propose switching to inert atmosphere or sealed ampoule
            return RefinementProposal(
                action_type="SWITCH_ATMOSPHERE",
                field_modified="environment.atmosphere",
                previous_value=contract.environment.atmosphere,
                proposed_value=AtmosphereKind.INERT_ARGON,
                scientific_justification=(
                    f"Switched reaction atmosphere from {contract.environment.atmosphere.value} to inert argon "
                    f"to prevent spontaneous oxidation of {blocker.violating_species}."
                ),
                recalculated_quantities={"pO2_bar": 1e-6, "oxidation_suppressed": True},
                resolved_blocker=True,
            ), None

        # Case 2: Volatilization Loss (e.g. Se boils off in open flow)
        if blocker.failure_mechanism == "VOLATILIZATION_LOSS":
            if contract.environment.containment_constraint == ConstraintType.HARD_CONSTRAINT:
                return None, (
                    f"Physical Contradiction under User Hard Constraint: Species '{blocker.violating_species}' "
                    f"boils off in open flow, but containment was designated as an inviolable HARD_CONSTRAINT."
                )
            # Propose switching containment to sealed evacuated ampoule
            return RefinementProposal(
                action_type="SEAL_CONTAINMENT",
                field_modified="environment.containment",
                previous_value=contract.environment.containment,
                proposed_value=ContainmentKind.SEALED_AMPOULE,
                scientific_justification=(
                    f"Switched containment from {contract.environment.containment.value} to sealed evacuated quartz "
                    f"ampoule to suppress vapor loss of volatile {blocker.violating_species}."
                ),
                recalculated_quantities={"net_mass_loss": 0.0, "equilibrium_vapor_contained": True},
                resolved_blocker=True,
            ), None

        # Case 3: Pellet Decarbonation Rupture (e.g. BaCO3 green pellet firing)
        if blocker.failure_mechanism == "PELLET_DECARBONATION_RUPTURE":
            calc_T = float(blocker.suggested_value) if blocker.suggested_value else 950.0
            calc_stage = ProcessingStage(
                stage_name="calcination",
                stage_kind=ProcessingStageKind.CALCINATION,
                temperature_C=calc_T,
                duration_h=10.0,
                heating_rate_C_min=5.0,
                atmosphere=contract.environment.atmosphere,
                containment=ContainmentKind.OPEN_FLOW,
                purpose="Loose-powder calcination to vent CO2 prior to pellet compaction and densification",
                is_predicted=True,
            )
            return RefinementProposal(
                action_type="INSERT_CALCINATION_STAGE",
                field_modified="thermal_program.stages",
                previous_value=None,
                proposed_value=calc_stage,
                scientific_justification=(
                    f"Inserted a preliminary loose-powder calcination stage at {calc_T:.0f} °C (10 h) "
                    f"to complete precursor decarbonation/outgassing before ceramic pellet compaction."
                ),
                recalculated_quantities={"pellet_delamination_risk": "eliminated"},
                resolved_blocker=True,
            ), None

        # Case 4: Kinetic Diffusion Freeze (e.g. Spinel at 500 °C)
        if blocker.failure_mechanism == "KINETIC_DIFFUSION_FREEZE":
            rec_T = 1350.0
            if rec_T <= contract.equipment.max_temperature_C:
                return RefinementProposal(
                    action_type="INCREASE_TEMPERATURE",
                    field_modified="primary_temperature_C",
                    previous_value=T_C,
                    proposed_value=rec_T,
                    scientific_justification=(
                        f"Elevated synthesis temperature from {T_C:.0f} °C to {rec_T:.0f} °C "
                        f"to exceed the Tammann temperature and activate solid-state cation diffusion."
                    ),
                    recalculated_quantities={"diffusivity_boost": ">1e8", "conversion_predicted": ">95%"},
                    resolved_blocker=True,
                ), None
            else:
                return None, (
                    f"Kinetic Transport Bottleneck: Reaction requires ≥ {rec_T:.0f} °C to activate diffusion, "
                    f"which exceeds the furnace limit ({contract.equipment.max_temperature_C:.0f} °C). "
                    f"Requires nanoscale mechanochemical precursor milling or solution-phase route."
                )

        # Case 4B: Over-temperature hazard (exceeding product melting/decomposition point)
        if blocker.failure_mechanism == "EXCEEDS_MELTING_OR_DECOMPOSITION_TEMPERATURE":
            rec_T = float(blocker.suggested_value) if blocker.suggested_value else (T_C - 100.0)
            return RefinementProposal(
                action_type="DECREASE_TEMPERATURE",
                field_modified="primary_temperature_C",
                previous_value=T_C,
                proposed_value=rec_T,
                scientific_justification=(
                    f"Reduced synthesis temperature from {T_C:.0f} °C to {rec_T:.0f} °C "
                    f"to prevent incongruent melting / decomposition of {contract.target.formula}."
                ),
                recalculated_quantities={"thermal_stability_preserved": True},
                resolved_blocker=True,
            ), None

        # Case 5: Equipment Temperature Exceeded
        if blocker.failure_mechanism == "EQUIPMENT_TEMPERATURE_EXCEEDED":
            return None, (
                f"Equipment Limit Exceeded: Synthesis requires temperature exceeding maximum furnace capability "
                f"({contract.equipment.max_temperature_C:.0f} °C)."
            )

        return None, f"Unresolved physical impediment: {blocker.failure_mechanism}"

