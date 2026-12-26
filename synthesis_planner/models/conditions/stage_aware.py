"""Stage-aware synthesis temperature and thermal schedule expert.

Provides fine-grained, stage-specific temperature, duration, atmosphere, and
physical validation for:
- Calcination (carbonate, oxalate, hydroxide, nitrate outgassing / pre-reaction)
- Synthesis reaction (direct solid-state reaction heating in air/inert/sealed ampoule)
- Sintering (ceramic pellet densification and grain growth)
- Annealing (defect equilibration, oxygen stoichiometry tuning)

Models are trained on verified reaction-level records (Dataset A) with split-conformal
calibration for certified 80% coverage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.chem.plan_invariant import PlanInvariantResult, verify_final_plan_chemistry
from synthesis_planner.models.conditions.features import precursor_class, reaction_features
from synthesis_planner.models.conditions.models import QuantileXGB
from synthesis_planner.models.conditions.stage_selector import (
    CANONICAL_STAGE_ORDER,
    StageNecessity,
    StageSelectionResult,
    StageSelector,
)
from synthesis_planner.paths import CHECKPOINT_DIR

STAGE_NAMES = ("calcination", "synthesis_reaction", "sintering", "annealing")

# Known thermal thresholds for physical sanity checks
DECOMPOSITION_MIN_T = {
    "BaCO3": 850.0,
    "SrCO3": 800.0,
    "CaCO3": 700.0,
    "Li2CO3": 650.0,
    "Na2CO3": 650.0,
    "K2CO3": 650.0,
    "MgCO3": 450.0,
    "MnCO3": 400.0,
    "FeCO3": 380.0,
    "Al(OH)3": 300.0,
    "Fe(OH)3": 250.0,
}

VOLATILE_ELEMENTS_LOW_T = {
    "Tl": 450.0,  # Thallium halides/chalcogenides volatilize at moderate T
    "Hg": 300.0,
    "As": 500.0,
    "Se": 600.0,
    "S": 450.0,
    "Bi": 850.0,  # Bi2O3 volatilization onset ~850-900 °C
    "Pb": 850.0,  # PbO loss onset ~850 °C
    "Li": 950.0,  # Li2O loss from cathodes >950 °C
}

MELTING_BOUNDS_APPROX = {
    "YBa2Cu3O7": 1010.0,  # Peritectic decomposition ~1010-1030 °C
    "Bi2Sr2CaCu2O8": 890.0, # Incongruent melting ~890 °C
    "LiCoO2": 1100.0,      # Decomposition/reduction ~1000-1100 °C
    "Sr2TlCl5": 550.0,     # Melting/sublimation ~500-600 °C
    "CsPbBr3": 567.0,      # Congruent melting 567 °C
}


@dataclass(frozen=True)
class ThermalStep:
    stage: str
    temperature_C: float  # Median (q50)
    temperature_interval: tuple[float, float]  # Calibrated (q10, q90)
    duration_h: float  # Median (q50)
    duration_interval: tuple[float, float]  # Calibrated (q10, q90)
    atmosphere: str  # e.g. "air", "O2", "inert", "sealed_quartz_tube"
    notes: str | None = None
    warnings: list[str] = field(default_factory=list)
    uncertainty_flags: list[str] = field(default_factory=list)
    phase_formation_kinetics: str = "UNKNOWN"
    cooling_profile: str = "UNKNOWN"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["temperature_interval"] = list(self.temperature_interval)
        d["duration_interval"] = list(self.duration_interval)
        return d


class ScheduleDecisionStatus(str, Enum):
    CONDITIONALLY_RECOMMENDED = "CONDITIONALLY_RECOMMENDED"
    REQUIRES_EXPERT_REVIEW = "REQUIRES_EXPERT_REVIEW"
    PHYSICAL_CONFLICT = "PHYSICAL_CONFLICT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass
class StageSchedule:
    target: str
    precursors: tuple[str, ...]
    objective: str
    steps: list[ThermalStep]
    primary_steps: list[ThermalStep] = field(default_factory=list)
    conditional_steps: list[ThermalStep] = field(default_factory=list)
    unknown_steps: list[ThermalStep] = field(default_factory=list)
    schedule_tier: Literal["RECOMMENDED_PRIMARY", "CONDITIONAL_PROTOCOL", "EXPERIMENTAL_UNVERIFIED"] = "RECOMMENDED_PRIMARY"
    stage_decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    physical_checks: list[str] = field(default_factory=list)
    uncertainty_flags: list[str] = field(default_factory=list)
    atmosphere_notes: list[str] = field(default_factory=list)
    structural_order_valid: bool = True
    decision_status: Literal["CONDITIONALLY_RECOMMENDED", "REQUIRES_EXPERT_REVIEW", "PHYSICAL_CONFLICT", "INSUFFICIENT_EVIDENCE"] = "CONDITIONALLY_RECOMMENDED"
    decision_summary: str = ""
    decision_conflicts: list[str] = field(default_factory=list)
    decision_reviews: list[str] = field(default_factory=list)
    plan_chemistry_valid: bool = True
    plan_chemistry_invariant: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "precursors": list(self.precursors),
            "objective": self.objective,
            "schedule_tier": self.schedule_tier,
            "decision_status": self.decision_status,
            "decision_summary": self.decision_summary,
            "decision_conflicts": self.decision_conflicts,
            "decision_reviews": self.decision_reviews,
            "plan_chemistry_valid": self.plan_chemistry_valid,
            "plan_chemistry_invariant": self.plan_chemistry_invariant,
            "steps": [s.to_dict() for s in self.steps],
            "primary_steps": [s.to_dict() for s in self.primary_steps],
            "conditional_steps": [s.to_dict() for s in self.conditional_steps],
            "unknown_steps": [s.to_dict() for s in self.unknown_steps],
            "stage_decisions": self.stage_decisions,
            "physical_checks": self.physical_checks,
            "uncertainty_flags": self.uncertainty_flags,
            "atmosphere_notes": self.atmosphere_notes,
            "structural_order_valid": self.structural_order_valid,
        }


def evaluate_schedule_decision(
    target: str,
    precursors: tuple[str, ...],
    objective: str,
    steps: list[ThermalStep],
    stage_decisions: dict[str, Any],
    physical_checks: list[str],
    uncertainty_flags: list[str],
    constraints: dict[str, Any] | None = None,
) -> tuple[ScheduleDecisionStatus, str, list[str], list[str], PlanInvariantResult]:
    """Deterministic decision gate for full thermal synthesis schedule recommendation.

    Distinguishes:
    1. CONDITIONALLY_RECOMMENDED: Supported stages; no physical constraints violated; uncertainties preserved.
    2. REQUIRES_EXPERT_REVIEW: Risk interval overlaps, autogenous vapor pressure, broad CI, or unverified stage necessity.
    3. PHYSICAL_CONFLICT: Median conditions violate fundamental phase, decomposition, containment, or thermal boundaries,
       or elemental-inventory / mass-balance invariants are violated.
    4. INSUFFICIENT_EVIDENCE: Essential conditions or scientific evidence missing.
    """
    conflicts: list[str] = []
    reviews: list[str] = []
    constraints = constraints or {}

    # 0. Enforce Final-Plan Chemistry Invariant (Elemental Inventory & Mass Conservation)
    step_atms = [s.atmosphere for s in steps]
    primary_atm = step_atms[0] if step_atms else "air"
    atm_check = constraints.get("atmosphere", primary_atm)
    cont_check = constraints.get("containment", "sealed_ampoule" if "sealed" in str(primary_atm).lower() else "open_flow")
    approved_precs = constraints.get("approved_precursors")

    inv_res = verify_final_plan_chemistry(
        target=target,
        precursors=precursors,
        atmosphere=atm_check,
        containment=cont_check,
        approved_precursors=approved_precs,
    )
    if not inv_res.valid:
        for detail in inv_res.violation_details:
            conflicts.append(detail)

    if not steps:
        return (
            ScheduleDecisionStatus.INSUFFICIENT_EVIDENCE,
            "No executable thermal processing stages were planned for this query.",
            [],
            ["no_executable_stages_planned"],
            inv_res,
        )

    try:
        target_comp = parse_formula(target).composition.get_el_amt_dict()
        target_els = set(target_comp.keys())
    except Exception:
        target_els = set()

    # 1. Evaluate Hard Physical Conflicts (Median condition violations)
    # (a) Check Melting / Decomposition Boundary on Median T
    if target in MELTING_BOUNDS_APPROX:
        t_melt = MELTING_BOUNDS_APPROX[target]
        for s in steps:
            if s.temperature_C >= t_melt:
                conflicts.append(
                    f"Predicted median temperature ({s.temperature_C:.1f} °C) for stage '{s.stage}' "
                    f"exceeds known melting / peritectic decomposition boundary of {target} ({t_melt:.0f} °C)."
                )

    # (b) Check Mandatory Salt Decomposition on Median T for Calcination
    calc_step = next((s for s in steps if s.stage == "calcination"), None)
    if calc_step:
        for p in precursors:
            if p in DECOMPOSITION_MIN_T:
                min_t = DECOMPOSITION_MIN_T[p]
                if calc_step.temperature_C < min_t - 50.0:
                    conflicts.append(
                        f"Predicted calcination median temperature ({calc_step.temperature_C:.1f} °C) "
                        f"is insufficient for decomposition of {p} (onset ~{min_t:.0f} °C)."
                    )

    # (c) Check Atmosphere / Containment Conflicts
    for s in steps:
        atm_lower = s.atmosphere.lower()
        if "air" in atm_lower and (target_els & {"S", "Se", "Te"}):
            conflicts.append(
                f"Stage '{s.stage}' plans open air atmosphere for oxidation-sensitive chalcogenide target ({target}). "
                "Requires sealed quartz ampoule or inert gas."
            )
        if "air" in atm_lower and ("O" not in target_els and (target_els & {"C", "N", "B", "Si"})):
            conflicts.append(
                f"Stage '{s.stage}' plans open air atmosphere for non-oxide ceramic target ({target}). "
                "Requires inert atmosphere or sealed containment."
            )

    # (d) Check Physical Inversions & Warnings
    for chk in physical_checks:
        if "Physical anomaly" in chk or "Physical conflict" in chk:
            if chk not in conflicts:
                conflicts.append(chk)

    conflicts = list(dict.fromkeys(conflicts))
    reviews = list(dict.fromkeys(reviews))

    if conflicts:
        summary = (
            f"REJECTED: {len(conflicts)} hard physical/chemical conflict(s) detected. "
            "Proposed median conditions or elemental inventory violate fundamental thermodynamic/phase boundaries."
        )
        return ScheduleDecisionStatus.PHYSICAL_CONFLICT, summary, conflicts, reviews, inv_res

    # 2. Evaluate Expert Review Conditions (Interval overlaps, volatility, broad CI, unknown stages)
    # (a) Upper Interval Melting Overlap (Median safe, but upper interval risks melting)
    if target in MELTING_BOUNDS_APPROX:
        t_melt = MELTING_BOUNDS_APPROX[target]
        for s in steps:
            t_high = s.temperature_interval[1]
            if s.temperature_C < t_melt and t_high >= t_melt:
                reviews.append(
                    f"Upper prediction interval ({t_high:.1f} °C) for stage '{s.stage}' extends above "
                    f"known decomposition / melting threshold of {target} ({t_melt:.0f} °C)."
                )

    # (b) Volatile Species & Vapor Pressure Containment
    for s in steps:
        t_high = s.temperature_interval[1]
        atm_lower = s.atmosphere.lower()
        is_sealed = "sealed" in atm_lower
        for el, max_open_t in VOLATILE_ELEMENTS_LOW_T.items():
            if el in target_els:
                if not is_sealed and t_high > max_open_t:
                    reviews.append(
                        f"Volatile element '{el}' present in {target}; upper predicted interval ({t_high:.1f} °C) "
                        f"exceeds open volatility threshold ({max_open_t:.0f} °C) without sealed containment."
                    )
                elif is_sealed and t_high > max_open_t:
                    reviews.append(
                        f"Sealed ampoule synthesis with volatile element '{el}': upper interval ({t_high:.1f} °C) "
                        f"generates substantial autogenous vapor pressure; tube volume and wall thickness require expert review."
                    )

    # (c) Broad Prediction Intervals
    for s in steps:
        width_T = s.temperature_interval[1] - s.temperature_interval[0]
        if width_T >= 600.0:
            reviews.append(
                f"Broad temperature prediction interval for stage '{s.stage}' "
                f"({s.temperature_interval[0]:.1f}–{s.temperature_interval[1]:.1f} °C, width={width_T:.1f} °C)."
            )

    # (d) Unknown / Unverified Stage Necessity
    for s in steps:
        dec = stage_decisions.get(s.stage)
        if isinstance(dec, dict):
            nec = dec.get("necessity")
        elif hasattr(dec, "necessity"):
            nec = dec.necessity.value if hasattr(dec.necessity, "value") else str(dec.necessity)
        else:
            nec = None
        if nec == "UNKNOWN":
            reviews.append(f"Stage '{s.stage}' has UNKNOWN necessity for this composition; unverified in literature.")

    # (e) Unmodeled Stage Fallback
    if "unmodeled_stage_conservative_fallback" in uncertainty_flags:
        reviews.append("Schedule contains an unmodeled stage relying on conservative synthesis_reaction bounds.")

    reviews = list(dict.fromkeys(reviews))

    if reviews:
        summary = (
            f"REQUIRES EXPERT REVIEW: {len(reviews)} condition(s) require chemist evaluation before execution "
            "(risk interval overlap, autogenous vapor pressure, broad CI, or unverified stage necessity)."
        )
        return ScheduleDecisionStatus.REQUIRES_EXPERT_REVIEW, summary, conflicts, reviews, inv_res

    # 3. Clean Conditional Recommendation
    summary = (
        "CONDITIONALLY RECOMMENDED: Proposed stages and median conditions are physically consistent "
        "and supported for the requested objective. Unresolved kinetics and cooling uncertainties remain visible."
    )
    return ScheduleDecisionStatus.CONDITIONALLY_RECOMMENDED, summary, conflicts, reviews, inv_res


class StageAwareTemperatureExpert:
    """Expert for stage-specific temperature and duration prediction with calibrated intervals."""

    def __init__(self, checkpoint_dir: Path | None = None):
        if checkpoint_dir is None:
            checkpoint_dir = CHECKPOINT_DIR / "conditions" / "stage_aware_chrono_A"
        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.exists():
            raise FileNotFoundError(f"Stage-aware checkpoint directory missing: {self.checkpoint_dir}")

        self.models_T: dict[str, QuantileXGB] = {}
        self.models_time: dict[str, QuantileXGB] = {}

        for stage in STAGE_NAMES:
            p_T = self.checkpoint_dir / f"xgb_{stage}_T_C.json"
            p_time = self.checkpoint_dir / f"xgb_{stage}_time_h.json"
            if not p_T.exists():
                raise FileNotFoundError(f"Missing stage temperature checkpoint: {p_T}")
            if not p_time.exists():
                raise FileNotFoundError(f"Missing stage duration checkpoint: {p_time}")

            self.models_T[stage] = QuantileXGB.load(p_T)
            self.models_time[stage] = QuantileXGB.load(p_time)

        self.selector = StageSelector()

    def predict_stage(
        self,
        target: str,
        precursors: tuple[str, ...],
        stage: str,
        atmosphere_override: str | None = None,
    ) -> ThermalStep:
        """Predict conditions for a single stage with calibrated intervals and physical checks."""
        warnings: list[str] = []
        uncertainty: list[str] = []
        is_fallback = False

        if stage not in STAGE_NAMES:
            is_fallback = True
            warnings.append(
                f"Stage '{stage}' is not in supervised catalog {STAGE_NAMES}; "
                "falling back to conservative synthesis_reaction bounds."
            )
            eval_stage = "synthesis_reaction"
        else:
            eval_stage = stage

        # Compute reaction features
        feats = reaction_features(target, precursors)[np.newaxis, :]

        # Predict temperature
        q_T, _ = self.models_T[eval_stage].predict(feats)
        t_low, t_med, t_high = float(q_T[0, 0]), float(q_T[0, 1]), float(q_T[0, 2])

        # Predict duration (log10 hours)
        q_time, _ = self.models_time[eval_stage].predict(feats)
        d_low = float(10.0 ** q_time[0, 0])
        d_med = float(10.0 ** q_time[0, 1])
        d_high = float(10.0 ** q_time[0, 2])

        if is_fallback:
            # Conservative interval widening for unmodeled stage
            t_low = max(25.0, t_low - 75.0)
            t_high = t_high + 75.0
            d_low = max(0.1, d_low * 0.5)
            d_high = d_high * 2.0
            uncertainty.append("unmodeled_stage_conservative_fallback")

        # Determine stage-specific atmosphere
        stage_atm = atmosphere_override or self._deduce_stage_atmosphere(target, precursors, eval_stage)

        # Stage-specific physical sanity checks
        self._check_decomposition_bounds(precursors, eval_stage, t_low, t_med, warnings, uncertainty)
        self._check_volatility_bounds(target, precursors, eval_stage, t_low, t_high, stage_atm, warnings, uncertainty)
        self._check_melting_bounds(target, eval_stage, t_med, t_high, warnings, uncertainty)

        return ThermalStep(
            stage=stage,
            temperature_C=round(t_med, 1),
            temperature_interval=(round(t_low, 1), round(t_high, 1)),
            duration_h=round(d_med, 2),
            duration_interval=(round(d_low, 2), round(d_high, 2)),
            atmosphere=stage_atm,
            warnings=warnings,
            uncertainty_flags=uncertainty,
            phase_formation_kinetics="UNKNOWN",
            cooling_profile="UNKNOWN",
        )

    def predict_schedule(
        self,
        target: str,
        precursors: tuple[str, ...],
        stages: list[str] | None = None,
        objective: str = "pellet_sintering",
        constraints: dict[str, Any] | None = None,
        include_unknown: bool = False,
    ) -> StageSchedule:
        """Generate a complete multi-step thermal schedule with physical consistency checks and necessity tiers."""
        constraints = constraints or {}

        # If stages not explicitly provided, use the StageSelector
        if stages is not None:
            sel_res = self.selector.select_stages(
                target, precursors, objective=objective, constraints=constraints, explicit_stages=stages
            )
            exec_stages = stages
        else:
            sel_res = self.selector.select_stages(target, precursors, objective=objective, constraints=constraints)
            if include_unknown:
                all_requested = set(sel_res.primary_stages) | set(sel_res.conditional_stages) | set(sel_res.unknown_stages)
                exec_stages = [st for st in CANONICAL_STAGE_ORDER if st in all_requested]
            else:
                exec_stages = sel_res.stages

        step_map: dict[str, ThermalStep] = {}
        all_eval_stages = list(dict.fromkeys(exec_stages + sel_res.primary_stages + sel_res.conditional_stages + sel_res.unknown_stages))
        for st in all_eval_stages:
            step_map[st] = self.predict_stage(target, precursors, st)

        steps = [step_map[st] for st in exec_stages]
        primary_steps = [step_map[st] for st in sel_res.primary_stages]
        conditional_steps = [step_map[st] for st in sel_res.conditional_stages]
        unknown_steps = [step_map[st] for st in sel_res.unknown_stages]

        # Determine schedule tier
        if not primary_steps and not conditional_steps:
            schedule_tier = "EXPERIMENTAL_UNVERIFIED"
        elif any(
            sel_res.stage_decisions.get(st, None) and sel_res.stage_decisions[st].necessity == StageNecessity.UNKNOWN
            for st in exec_stages
        ):
            schedule_tier = "EXPERIMENTAL_UNVERIFIED"
        elif len(conditional_steps) > 0 and any(st in exec_stages for st in sel_res.conditional_stages):
            schedule_tier = "CONDITIONAL_PROTOCOL"
        else:
            schedule_tier = "RECOMMENDED_PRIMARY"

        # Cross-step consistency checks
        physical_checks: list[str] = []
        uncertainty_flags: list[str] = list(sel_res.uncertainty_flags)
        atmosphere_notes: list[str] = []

        calc_step = step_map.get("calcination") if "calcination" in exec_stages else None
        sint_step = step_map.get("sintering") if "sintering" in exec_stages else None
        ann_step = step_map.get("annealing") if "annealing" in exec_stages else None

        if calc_step and sint_step:
            if calc_step.temperature_C >= sint_step.temperature_C:
                msg = (
                    f"Physical anomaly: Calcination temperature ({calc_step.temperature_C} °C) "
                    f"is >= Sintering temperature ({sint_step.temperature_C} °C)."
                )
                physical_checks.append(msg)
                uncertainty_flags.append("temperature_inversion_detected")
            else:
                physical_checks.append(
                    f"Calcination ({calc_step.temperature_C} °C) properly precedes sintering ({sint_step.temperature_C} °C) by "
                    f"{sint_step.temperature_C - calc_step.temperature_C:.1f} °C."
                )

        if ann_step and sint_step:
            if ann_step.temperature_C >= sint_step.temperature_C:
                msg = (
                    f"Physical anomaly: Annealing temperature ({ann_step.temperature_C} °C) "
                    f"is >= Sintering temperature ({sint_step.temperature_C} °C)."
                )
                physical_checks.append(msg)
                uncertainty_flags.append("annealing_temperature_inversion")
            else:
                physical_checks.append(
                    f"Post-synthesis annealing ({ann_step.temperature_C} °C) properly follows sintering ({sint_step.temperature_C} °C) by "
                    f"{sint_step.temperature_C - ann_step.temperature_C:.1f} °C."
                )

        for s in steps:
            if s.warnings:
                physical_checks.extend(s.warnings)
            if s.uncertainty_flags:
                uncertainty_flags.extend(s.uncertainty_flags)
            atmosphere_notes.append(f"Stage '{s.stage}': {s.atmosphere}")

        # Deterministic Recommendation Gate
        decision_status, decision_summary, decision_conflicts, decision_reviews, inv_res = evaluate_schedule_decision(
            target=target,
            precursors=precursors,
            objective=objective,
            steps=steps,
            stage_decisions=sel_res.stage_decisions,
            physical_checks=physical_checks,
            uncertainty_flags=uncertainty_flags,
            constraints=constraints,
        )

        return StageSchedule(
            target=target,
            precursors=precursors,
            objective=objective,
            steps=steps,
            primary_steps=primary_steps,
            conditional_steps=conditional_steps,
            unknown_steps=unknown_steps,
            schedule_tier=schedule_tier,
            stage_decisions={k: v.to_dict() for k, v in sel_res.stage_decisions.items()},
            physical_checks=physical_checks,
            uncertainty_flags=list(dict.fromkeys(uncertainty_flags)),
            atmosphere_notes=atmosphere_notes,
            structural_order_valid=sel_res.structural_order_valid,
            decision_status=decision_status.value,
            decision_summary=decision_summary,
            decision_conflicts=decision_conflicts,
            decision_reviews=decision_reviews,
            plan_chemistry_valid=inv_res.valid,
            plan_chemistry_invariant=inv_res.to_dict(),
        )

    def _deduce_stage_atmosphere(
        self,
        target: str,
        precursors: tuple[str, ...],
        stage: str,
    ) -> str:
        """Infer scientifically sound atmosphere for the specific thermal stage."""
        prec_classes = [precursor_class(p) for p in precursors]
        try:
            target_comp = parse_formula(target).composition.get_el_amt_dict()
            target_els = set(target_comp.keys())
        except Exception:
            target_els = set()

        # Cuprate oxygen annealing
        if stage == "annealing" and {"Cu", "O"} <= target_els:
            return "flowing_O2"

        # Chalcogenide / Halide sealed quartz ampoule
        if target_els & {"S", "Se", "Te"} or all(c in {"elemental", "sulfide", "selenide_telluride"} for c in prec_classes):
            return "sealed_quartz_tube"
        if target_els & {"F", "Cl", "Br", "I"} and not any(c == "carbonate" for c in prec_classes):
            return "sealed_quartz_tube_or_inert"

        # Non-oxide intermetallics / carbides / silicides / nitrides
        if "O" not in target_els:
            return "argon_inert"

        # Standard oxide ceramic
        if stage == "calcination":
            return "air_or_flowing_O2"
        return "air"

    def _check_decomposition_bounds(
        self,
        precursors: tuple[str, ...],
        stage: str,
        t_low: float,
        t_pred: float,
        warnings: list[str],
        uncertainty: list[str],
    ) -> None:
        """Verify calcination temperature suffices to decompose precursor salts."""
        if stage != "calcination":
            return
        for p in precursors:
            if p in DECOMPOSITION_MIN_T:
                min_t = DECOMPOSITION_MIN_T[p]
                if t_pred < min_t - 50.0:
                    warnings.append(
                        f"Predicted calcination temperature ({t_pred:.1f} °C) may be insufficient "
                        f"for complete decomposition of {p} (standard decomposition onset ~{min_t:.0f} °C)."
                    )
                    uncertainty.append(f"{p}_incomplete_decomposition_risk")
                elif t_low < min_t:
                    uncertainty.append(f"lower_interval_extends_below_{p}_decomposition_onset ({t_low:.1f} < {min_t:.0f} °C)")

    def _check_volatility_bounds(
        self,
        target: str,
        precursors: tuple[str, ...],
        stage: str,
        t_low: float,
        t_high: float,
        atmosphere: str,
        warnings: list[str],
        uncertainty: list[str],
    ) -> None:
        """Check for volatile species requiring temperature suppression or sealed conditions."""
        try:
            target_comp = parse_formula(target).composition.get_el_amt_dict()
        except Exception:
            return

        is_sealed = "sealed" in atmosphere.lower()

        for el, max_open_t in VOLATILE_ELEMENTS_LOW_T.items():
            if el in target_comp:
                if t_high > max_open_t:
                    uncertainty.append(f"upper_prediction_interval_extends_into_{el}_volatility_regime ({t_high:.1f} > {max_open_t:.0f} °C)")
                if not is_sealed and t_high > max_open_t:
                    warnings.append(
                        f"Volatile element '{el}' present in {target}; upper predicted interval ({t_high:.1f} °C) "
                        f"exceeds open volatility threshold ({max_open_t:.0f} °C). Requires sealed containment or suppressed T."
                    )

    def _check_melting_bounds(
        self,
        target: str,
        stage: str,
        t_med: float,
        t_high: float,
        warnings: list[str],
        uncertainty: list[str],
    ) -> None:
        """Check if median or upper temperature interval risks incongruent melting or peritectic decomposition."""
        if target in MELTING_BOUNDS_APPROX:
            t_melt = MELTING_BOUNDS_APPROX[target]
            if t_med >= t_melt:
                warnings.append(
                    f"Physical conflict: Predicted median temperature ({t_med:.1f} °C) exceeds "
                    f"known decomposition / melting threshold of {target} ({t_melt:.0f} °C)."
                )
                uncertainty.append(f"median_temperature_exceeds_{target}_melting_boundary")
            elif t_high >= t_melt:
                warnings.append(
                    f"Thermal safety warning: Upper prediction interval ({t_high:.1f} °C) extends into or above "
                    f"known decomposition / melting threshold of {target} ({t_melt:.0f} °C)."
                )
                uncertainty.append(f"upper_interval_exceeds_{target}_melting_boundary")
