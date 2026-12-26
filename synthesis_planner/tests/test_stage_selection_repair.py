"""Regression test suite for stage-selection repair and full schedule predictions.

Verifies:
1. Processing objective conditioning: powder_synthesis skips sintering (NOT_APPLICABLE).
2. Conservative annealing: unverified annealing remains UNKNOWN for general oxides.
3. Domain-specific exceptions: cuprate superconductors retain SUPPORTED flowing_O2 annealing.
4. Explicit stage overrides: user-specified stages are executed directly without selector gating.
5. Structural stage ordering: stage sequences strictly preserve canonical physical order.
6. Modeled denominator accounting invariants: mathematical reconciliation is verified.
7. Schedule tiers and backward compatibility: StageSchedule tiering and ThermalStep attributes.
"""

import pandas as pd
import pytest

from synthesis_planner.models.conditions.stage_selector import (
    CANONICAL_STAGE_ORDER,
    StageNecessity,
    StageSelector,
)
from synthesis_planner.models.conditions.stage_aware import (
    StageAwareTemperatureExpert,
    StageSchedule,
)
from synthesis_planner.paths import PROCESSED_DIR


@pytest.fixture(scope="module")
def selector():
    return StageSelector()


@pytest.fixture(scope="module")
def expert():
    return StageAwareTemperatureExpert()


def test_powder_synthesis_skips_sintering(selector, expert):
    """Verify that powder_synthesis objective marks sintering as NOT_APPLICABLE and omits it."""
    target = "BaTiO3"
    precs = ("BaCO3", "TiO2")
    
    res = selector.select_stages(target, precs, objective="powder_synthesis")
    assert res.stage_decisions["sintering"].necessity == StageNecessity.NOT_APPLICABLE
    assert "sintering" not in res.stages
    assert "sintering" in res.excluded_stages

    # End-to-end schedule prediction reflects omission
    sched = expert.predict_schedule(target, precs, objective="powder_synthesis")
    sched_stages = [s.stage for s in sched.steps]
    assert "sintering" not in sched_stages


def test_unverified_annealing_remains_unknown(selector, expert):
    """Verify that general oxides do not get arbitrary annealing steps fabricated."""
    target = "LiCoO2"
    precs = ("Li2CO3", "Co3O4")
    
    res = selector.select_stages(target, precs, objective="pellet_sintering")
    assert res.stage_decisions["annealing"].necessity == StageNecessity.UNKNOWN
    assert "annealing" in res.unknown_stages
    assert "annealing" not in res.stages

    sched = expert.predict_schedule(target, precs, objective="pellet_sintering")
    assert "annealing" not in [s.stage for s in sched.steps]
    assert sched.schedule_tier in ("RECOMMENDED_PRIMARY", "CONDITIONAL_PROTOCOL")


def test_cuprate_annealing_is_supported_in_flowing_o2(selector, expert):
    """Verify that cuprate superconductors (YBCO) retain SUPPORTED annealing in flowing O2."""
    target = "YBa2Cu3O7"
    precs = ("Y2O3", "BaCO3", "CuO")
    
    res = selector.select_stages(target, precs, objective="pellet_sintering")
    assert res.stage_decisions["annealing"].necessity == StageNecessity.SUPPORTED
    assert "annealing" in res.primary_stages
    assert "annealing" in res.stages

    sched = expert.predict_schedule(target, precs, objective="pellet_sintering")
    ann_step = next((s for s in sched.steps if s.stage == "annealing"), None)
    assert ann_step is not None
    assert ann_step.atmosphere == "flowing_O2"
    assert ann_step.temperature_C < 700.0  # Proper lower-T defect equilibration


def test_explicit_user_stage_override(expert):
    """Verify that user explicit stage overrides work directly without requiring selector gating."""
    target = "LiCoO2"
    precs = ("Li2CO3", "Co3O4")
    
    # User explicitly requests a custom 3-stage protocol: calcination, sintering, annealing
    custom_stages = ["calcination", "sintering", "annealing"]
    sched = expert.predict_schedule(target, precs, stages=custom_stages)
    
    assert [s.stage for s in sched.steps] == custom_stages
    assert sched.stage_decisions["calcination"]["necessity"] == StageNecessity.USER_REQUESTED.value
    assert sched.stage_decisions["sintering"]["necessity"] == StageNecessity.USER_REQUESTED.value
    assert sched.stage_decisions["annealing"]["necessity"] == StageNecessity.USER_REQUESTED.value


def test_structural_stage_ordering_invariants(selector, expert):
    """Verify that all inferred schedules strictly adhere to canonical physical order."""
    test_cases = [
        ("BaTiO3", ("BaCO3", "TiO2"), "pellet_sintering"),
        ("BaTiO3", ("BaCO3", "TiO2"), "powder_synthesis"),
        ("LiCoO2", ("Li2CO3", "Co3O4"), "pellet_sintering"),
        ("YBa2Cu3O7", ("Y2O3", "BaCO3", "CuO"), "pellet_sintering"),
        ("Sr2TlCl5", ("SrCl2", "TlCl"), "sealed_ampoule_synthesis"),
        ("In0.01Bi1.99S3", ("In2S3", "Bi2S3"), "sealed_ampoule_synthesis"),
    ]
    for target, precs, obj in test_cases:
        res = selector.select_stages(target, precs, objective=obj)
        assert res.structural_order_valid is True
        
        # Verify order in res.stages matches canonical order
        stage_indices = [CANONICAL_STAGE_ORDER.index(s) for s in res.stages]
        assert stage_indices == sorted(stage_indices)

        sched = expert.predict_schedule(target, precs, objective=obj)
        assert sched.structural_order_valid is True
        sched_indices = [CANONICAL_STAGE_ORDER.index(s.stage) for s in sched.steps]
        assert sched_indices == sorted(sched_indices)


def test_denominator_reconciliation_invariants():
    """Verify that test set stage denominators strictly match mathematical accounting."""
    parquet_path = PROCESSED_DIR / "stage_aware_records.parquet"
    if not parquet_path.exists():
        pytest.skip("Processed stage aware parquet not found")
        
    df = pd.read_parquet(parquet_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    assert len(test_df) == 1605

    stages = ["calcination", "synthesis_reaction", "sintering", "annealing"]
    counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    total_modeled = 0

    for _, row in test_df.iterrows():
        k = sum(1 for st in stages if pd.notna(row[f"{st}_T_C"]))
        counts[k] += 1
        total_modeled += k

    assert counts[0] == 390
    assert counts[1] == 824
    assert counts[2] == 347
    assert counts[3] == 44
    assert counts[4] == 0
    assert total_modeled == 1650
    assert (counts[2] + counts[3]) == 391  # Multi-stage eligible reactions


def test_stage_schedule_tiering_and_backward_compatibility(expert):
    """Verify StageSchedule fields, tiers, and serialization backward compatibility."""
    sched = expert.predict_schedule("LiCoO2", ("Li2CO3", "Co3O4"), objective="pellet_sintering")
    
    assert isinstance(sched, StageSchedule)
    assert sched.schedule_tier in ("RECOMMENDED_PRIMARY", "CONDITIONAL_PROTOCOL", "EXPERIMENTAL_UNVERIFIED")
    assert hasattr(sched, "primary_steps")
    assert hasattr(sched, "conditional_steps")
    assert hasattr(sched, "unknown_steps")
    assert hasattr(sched, "steps")
    
    # Verify backward compatible serialization dict
    d = sched.to_dict()
    assert "schedule_tier" in d
    assert "steps" in d
    assert "primary_steps" in d
    assert "conditional_steps" in d
    assert "unknown_steps" in d
    assert "stage_decisions" in d
    assert "physical_checks" in d
    assert "uncertainty_flags" in d

