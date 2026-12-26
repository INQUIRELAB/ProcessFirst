"""Multi-Objective Physics-Guided Candidate Ranking Policy.

Implements true Pareto multi-objective ranking and transparent feasibility screening:
1. Inviolable hard-constraint screening (atmosphere, containment, inventory, equipment limits).
2. Stoichiometric balance and elemental conservation validation.
3. Multi-objective criteria evaluation:
   - f1: Normalized thermodynamic driving force (ΔrG in kJ per mole of target product).
   - f2: Empirical precedent support (literature DOI match vs novel mechanism).
   - f3: Operational stage complexity (number of thermal and handling stages).
   - f4: Containment & volatility hazard index (0: open crucible, 1: gas flow, 2: low-P ampoule, 3: high-P ampoule).
   - f5: Epistemic uncertainty count (unmeasured physical quantities, untabulated diffusivities).
4. Strict Pareto non-domination computation:
   - Identifies and reports the exact Pareto non-dominated frontier.
   - Explicitly handles incomparable candidates with missing thermochemical data without fabricating scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CandidateRouteProfile:
    """Multi-objective attributes of a synthesis route candidate."""
    route_id: str
    precursors: List[str]
    target: str
    hard_constraints_satisfied: bool
    stoichiometrically_balanced: bool
    dG_normalized_kJ_mol: Optional[float] = None
    has_missing_thermo: bool = False
    precedent_score: float = 0.5            # 1.0 = verified literature, 0.5 = model prediction, 0.0 = unsupported
    operational_stages: int = 1
    hazard_level: int = 0                   # 0 = open ambient, 1 = inert flow, 2 = low-P ampoule, 3 = high-P ampoule
    uncertainty_count: int = 0
    is_pareto_nondominated: bool = False
    ranking_status: str = "FEASIBLE"        # "FEASIBLE", "INFEASIBLE_HARD_CONSTRAINT", "INCOMPARABLE_MISSING_DATA"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route_id": self.route_id,
            "precursors": self.precursors,
            "target": self.target,
            "hard_constraints_satisfied": self.hard_constraints_satisfied,
            "stoichiometrically_balanced": self.stoichiometrically_balanced,
            "dG_normalized_kJ_mol": round(self.dG_normalized_kJ_mol, 2) if self.dG_normalized_kJ_mol is not None else None,
            "has_missing_thermo": self.has_missing_thermo,
            "precedent_score": round(self.precedent_score, 2),
            "operational_stages": self.operational_stages,
            "hazard_level": self.hazard_level,
            "uncertainty_count": self.uncertainty_count,
            "is_pareto_nondominated": self.is_pareto_nondominated,
            "ranking_status": self.ranking_status,
            "notes": self.notes,
        }


def dominates(a: CandidateRouteProfile, b: CandidateRouteProfile) -> bool:
    """Return True if candidate A Pareto-dominates candidate B."""
    # Cannot evaluate domination if either has missing thermodynamic data
    if a.has_missing_thermo or b.has_missing_thermo:
        return False
    if a.dG_normalized_kJ_mol is None or b.dG_normalized_kJ_mol is None:
        return False

    # Objectives to minimize:
    # 1. dG_normalized (more negative is better)
    # 2. precedent deficit (1.0 - precedent_score, lower deficit is better)
    # 3. operational stages
    # 4. hazard level
    # 5. uncertainty count
    obj_a = (
        a.dG_normalized_kJ_mol,
        1.0 - a.precedent_score,
        float(a.operational_stages),
        float(a.hazard_level),
        float(a.uncertainty_count),
    )
    obj_b = (
        b.dG_normalized_kJ_mol,
        1.0 - b.precedent_score,
        float(b.operational_stages),
        float(b.hazard_level),
        float(b.uncertainty_count),
    )

    # A dominates B if A is <= B in all objectives, and < B in at least one objective
    at_least_as_good = all(oa <= ob for oa, ob in zip(obj_a, obj_b))
    strictly_better = any(oa < ob for oa, ob in zip(obj_a, obj_b))
    return at_least_as_good and strictly_better


def evaluate_pareto_ranking(
    candidates: List[CandidateRouteProfile],
) -> Tuple[List[CandidateRouteProfile], List[CandidateRouteProfile]]:
    """Partition candidates into Pareto-nondominated set and dominated/incomparable routes."""
    feasible_comparable: List[CandidateRouteProfile] = []
    incomparable_or_infeasible: List[CandidateRouteProfile] = []

    for c in candidates:
        if not c.hard_constraints_satisfied:
            c.ranking_status = "INFEASIBLE_HARD_CONSTRAINT"
            c.is_pareto_nondominated = False
            incomparable_or_infeasible.append(c)
        elif not c.stoichiometrically_balanced:
            c.ranking_status = "INFEASIBLE_UNBALANCED"
            c.is_pareto_nondominated = False
            incomparable_or_infeasible.append(c)
        elif c.has_missing_thermo or c.dG_normalized_kJ_mol is None:
            c.ranking_status = "INCOMPARABLE_MISSING_DATA"
            c.is_pareto_nondominated = False
            c.notes = "Excluded from strict Pareto comparison: finite-temperature thermodynamic data is untabulated."
            incomparable_or_infeasible.append(c)
        else:
            feasible_comparable.append(c)

    # Determine Pareto non-dominated set among comparable routes
    nondominated_set: List[CandidateRouteProfile] = []
    for i, a in enumerate(feasible_comparable):
        is_dom = False
        for j, b in enumerate(feasible_comparable):
            if i != j and dominates(b, a):
                is_dom = True
                break
        if not is_dom:
            a.is_pareto_nondominated = True
            nondominated_set.append(a)
        else:
            a.is_pareto_nondominated = False

    return nondominated_set, feasible_comparable + incomparable_or_infeasible


# =========================================================================
# BACKWARD COMPATIBILITY INTERFACE
# =========================================================================

@dataclass
class RouteScoringBreakdown:
    """Detailed multi-criteria scoring breakdown for a synthesis route candidate."""
    hard_constraints_satisfied: bool
    stoichiometrically_balanced: bool
    precedent_score: float             # 0.0 to 1.0
    thermodynamic_score: float         # 0.0 to 1.0 (1.0 for dG <= -50 kJ/mol, 0.85 for dG <= 0, 0 for dG > 0)
    redox_volatility_score: float      # 0.0 to 1.0
    kinetic_score: float               # 0.0 to 1.0 (based on predicted conversion)
    stage_complexity_penalty: float    # negative or 0.0 (-0.04 per stage beyond 1)
    uncertainty_deduction: float       # negative or 0.0 (-0.05 per unknown parameter / assumption)
    composite_score: float             # overall multi-criteria score (0.0 to 1.0)
    is_pareto_nondominated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hard_constraints_satisfied": self.hard_constraints_satisfied,
            "stoichiometrically_balanced": self.stoichiometrically_balanced,
            "precedent_score": round(self.precedent_score, 3),
            "thermodynamic_score": round(self.thermodynamic_score, 3),
            "redox_volatility_score": round(self.redox_volatility_score, 3),
            "kinetic_score": round(self.kinetic_score, 3),
            "stage_complexity_penalty": round(self.stage_complexity_penalty, 3),
            "uncertainty_deduction": round(self.uncertainty_deduction, 3),
            "composite_score": round(self.composite_score, 3),
            "is_pareto_nondominated": self.is_pareto_nondominated,
        }


def score_route_candidate(
    hard_ok: bool,
    stoich_ok: bool,
    precedent_score: float,
    dG_kJ_mol: Optional[float],
    redox_vol_ok: bool,
    predicted_conversion: float,
    num_stages: int,
    uncertain_claims_count: int = 0,
    model_score: Optional[float] = None,
    precursor_hazard_penalty: float = 0.0,
) -> RouteScoringBreakdown:
    """Calculate multi-criteria scoring breakdown for a proposed route."""
    import math

    if not hard_ok or not stoich_ok or not redox_vol_ok:
        thermo_score = 0.0
        kin_score = 0.0
        prec_score = 0.0
        redox_score = 0.0
        stage_pen = 0.0
        uncert_pen = 0.0
        composite = 0.0
    else:
        # 1. Thermodynamic Score
        if dG_kJ_mol is not None:
            if dG_kJ_mol <= -50.0:
                thermo_score = 1.0
            elif dG_kJ_mol <= 0.0:
                thermo_score = 0.85
            elif dG_kJ_mol <= 5.0:
                thermo_score = 0.3
            else:
                thermo_score = 0.0
        else:
            thermo_score = 0.5  # unmeasured/missing thermodynamic data

        # 2. Kinetic Score
        kin_score = min(1.0, max(0.0, float(predicted_conversion)))

        # 3. Precedent / Learned Model Score
        eff_prec = float(precedent_score)
        if model_score is not None:
            # Model score is negative log-prob (e.g. -2.0 to -8.0)
            # Sigmoid scaling centered at -3.8 gives smooth transition between 0.60 and 0.90
            conf_scale = 1.0 / (1.0 + math.exp(-min(5.0, max(-5.0, model_score + 3.8))))
            eff_prec = 0.60 + 0.30 * conf_scale
        prec_score = min(1.0, max(0.0, eff_prec))

        # 4. Redox / Volatility Score
        redox_score = 1.0 if redox_vol_ok else 0.0

        # 5. Operational Complexity Penalty
        # For ceramic synthesis, 1 or 2 stages (calcination + reaction) is standard, not penalized.
        stage_pen = -0.03 * max(0, num_stages - 2)

        # 6. Epistemic Uncertainty Deduction
        uncert_pen = -0.05 * max(0, uncertain_claims_count)

        # 7. Hazardous Precursor Penalty (e.g. pyrophoric pure metallic alkali/alkaline earths)
        haz_pen = -float(precursor_hazard_penalty)

        raw_composite = (
            0.25 * prec_score +
            0.35 * thermo_score +
            0.25 * kin_score +
            0.15 * redox_score +
            stage_pen +
            uncert_pen +
            haz_pen
        )
        composite = max(0.0, min(1.0, raw_composite))

    return RouteScoringBreakdown(
        hard_constraints_satisfied=hard_ok,
        stoichiometrically_balanced=stoich_ok,
        precedent_score=prec_score if hard_ok and stoich_ok else 0.0,
        thermodynamic_score=thermo_score,
        redox_volatility_score=redox_score,
        kinetic_score=kin_score,
        stage_complexity_penalty=stage_pen,
        uncertainty_deduction=uncert_pen,
        composite_score=composite,
    )
