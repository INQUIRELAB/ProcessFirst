"""Regression tests for thermal schedule recommendation gate and operational physical constraints.

Verifies:
1. Hard median physical conflicts prevent actionable recommendation (PHYSICAL_CONFLICT).
2. Interval-overlap warnings trigger review without automatic hard rejection (REQUIRES_EXPERT_REVIEW).
3. UNKNOWN kinetics and cooling profiles remain visible and are never converted to PASS.
4. No silent temperature clamping: raw model medians and prediction intervals are strictly preserved.
5. Objective-aware stage selection and gate decisions.
6. Volatile containment autogenous vapor pressure triggers review.
7. Backward compatibility and serialization fidelity.
"""

import pytest
from synthesis_planner.models.conditions.stage_aware import (
    StageAwareTemperatureExpert,
    ScheduleDecisionStatus,
    StageSchedule,
)
from synthesis_planner.models.conditions.stage_selector import StageNecessity


@pytest.fixture(scope="module")
def expert():
    return StageAwareTemperatureExpert()


def test_hard_median_conflict_blocks_recommendation(expert):
    """Verify that a median temperature violating a known melting boundary triggers PHYSICAL_CONFLICT."""
    target = "Sr2TlCl5"
    precs = ("SrCl2", "TlCl")
    obj = "sealed_ampoule_synthesis"

    sched = expert.predict_schedule(target, precs, objective=obj)
    
    assert sched.decision_status == ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert len(sched.decision_conflicts) > 0
    assert any("exceeds known melting" in c or "Physical conflict" in c for c in sched.decision_conflicts)
    assert "REJECTED" in sched.decision_summary

    # Ensure median temperature is NOT clamped or modified
    synth_step = next(s for s in sched.steps if s.stage == "synthesis_reaction")
    assert synth_step.temperature_C > 800.0  # Raw model median preserved (919.2 °C)


def test_interval_overlap_triggers_expert_review_not_hard_rejection(expert):
    """Verify that an upper interval overlapping a melting boundary triggers review, not hard rejection."""
    target = "YBa2Cu3O7"
    precs = ("Y2O3", "BaCO3", "CuO")
    obj = "pellet_sintering"

    sched = expert.predict_schedule(target, precs, objective=obj)
    
    # Must NOT be PHYSICAL_CONFLICT because medians are below 1010 °C
    assert sched.decision_status != ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert sched.decision_status == ScheduleDecisionStatus.REQUIRES_EXPERT_REVIEW.value
    assert len(sched.decision_conflicts) == 0
    assert len(sched.decision_reviews) > 0
    assert any("extends into or above known decomposition / melting threshold" in r or "extends above" in r for r in sched.decision_reviews)


def test_unknown_kinetics_and_cooling_preserved(expert):
    """Verify that phase formation kinetics and cooling profiles remain UNKNOWN and never convert to PASS."""
    sched = expert.predict_schedule("BaTiO3", ("BaCO3", "TiO2"), objective="pellet_sintering")
    
    for s in sched.steps:
        assert s.phase_formation_kinetics == "UNKNOWN"
        assert s.cooling_profile == "UNKNOWN"
        assert s.phase_formation_kinetics != "PASS"
        assert s.cooling_profile != "PASS"


def test_no_silent_temperature_clamping(expert):
    """Verify that temperatures are never silently shifted to meet hard boundaries."""
    sched = expert.predict_schedule("Sr2TlCl5", ("SrCl2", "TlCl"), objective="sealed_ampoule_synthesis")
    step = sched.steps[0]
    
    # Model's raw median must be preserved exactly as predicted by XGBoost quantile model
    assert step.temperature_C == round(step.temperature_C, 1)
    assert step.temperature_C > 850.0  # Clearly unclamped


def test_objective_aware_gate_decisions(expert):
    """Verify clean conditional recommendations under appropriate processing objectives."""
    # Pellet sintering: calcination + sintering
    sched_pellet = expert.predict_schedule("BaTiO3", ("BaCO3", "TiO2"), objective="pellet_sintering")
    assert sched_pellet.decision_status == ScheduleDecisionStatus.CONDITIONALLY_RECOMMENDED.value
    assert "calcination" in [s.stage for s in sched_pellet.steps]
    assert "sintering" in [s.stage for s in sched_pellet.steps]
    assert len(sched_pellet.decision_conflicts) == 0

    # Powder synthesis: calcination only, sintering omitted
    sched_powder = expert.predict_schedule("BaTiO3", ("BaCO3", "TiO2"), objective="powder_synthesis")
    assert sched_powder.decision_status == ScheduleDecisionStatus.CONDITIONALLY_RECOMMENDED.value
    assert "calcination" in [s.stage for s in sched_powder.steps]
    assert "sintering" not in [s.stage for s in sched_powder.steps]
    assert len(sched_powder.decision_conflicts) == 0


def test_volatile_containment_requires_expert_review(expert):
    """Verify that volatile elements in sealed ampoules trigger autogenous vapor pressure review."""
    sched = expert.predict_schedule("In0.01Bi1.99S3", ("In2S3", "Bi2S3"), objective="sealed_ampoule_synthesis")
    
    assert sched.decision_status == ScheduleDecisionStatus.REQUIRES_EXPERT_REVIEW.value
    assert any("vapor pressure" in r for r in sched.decision_reviews)


def test_backward_compatibility_and_serialization(expert):
    """Verify complete StageSchedule dictionary serialization fidelity."""
    sched = expert.predict_schedule("LiCoO2", ("Li2CO3", "Co3O4"), objective="pellet_sintering")
    d = sched.to_dict()
    
    required_keys = [
        "target", "precursors", "objective", "schedule_tier",
        "decision_status", "decision_summary", "decision_conflicts", "decision_reviews",
        "steps", "primary_steps", "conditional_steps", "unknown_steps",
        "stage_decisions", "physical_checks", "uncertainty_flags",
        "atmosphere_notes", "structural_order_valid"
    ]
    for k in required_keys:
        assert k in d, f"Missing key {k} in serialized schedule dictionary"

