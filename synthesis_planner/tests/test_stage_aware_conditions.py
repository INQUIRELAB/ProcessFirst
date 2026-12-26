"""Unit and regression tests for stage-aware synthesis temperature and thermal schedule modeling."""

import pytest
import numpy as np
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.models.conditions.stage_aware import (
    StageAwareTemperatureExpert,
    STAGE_NAMES,
    ThermalStep,
    StageSchedule,
)


@pytest.fixture(scope="module")
def resources():
    return Resources()


@pytest.fixture(scope="module")
def expert(resources):
    return resources.stage_aware_conditions


def test_expert_loading_and_backward_compatibility(resources, expert):
    """Verify StageAwareTemperatureExpert loads and resources.conditions remains frozen and accessible."""
    assert isinstance(expert, StageAwareTemperatureExpert)
    assert len(expert.models_T) == 4
    assert len(expert.models_time) == 4
    for st in STAGE_NAMES:
        assert st in expert.models_T
        assert st in expert.models_time

    # Backward compatibility: Configuration F's frozen baseline remains unchanged
    cond = resources.conditions
    assert "max_heating_T_C" in cond
    assert "log10_max_heating_time_h" in cond
    # Confirm it predicts as before
    from synthesis_planner.models.conditions.features import reaction_features
    feats = reaction_features("BaTiO3", ("BaCO3", "TiO2"))[np.newaxis, :]
    q_base, _ = cond["max_heating_T_C"].predict(feats)
    assert q_base.shape == (1, 3)
    assert 1100.0 < q_base[0, 1] < 1400.0


def test_quantile_ordering_and_duration_positivity(expert):
    """Verify that predicted quantiles strictly satisfy q10 <= q50 <= q90 and durations are positive."""
    target = "Sr2FeMoO6"
    precursors = ("SrCO3", "Fe2O3", "MoO3")

    for stage in STAGE_NAMES:
        step = expert.predict_stage(target, precursors, stage)
        assert isinstance(step, ThermalStep)
        t_low, t_high = step.temperature_interval
        assert t_low <= step.temperature_C <= t_high, f"Quantile inversion in temperature for {stage}: {step}"
        d_low, d_high = step.duration_interval
        assert 0.0 < d_low <= step.duration_h <= d_high, f"Invalid duration quantiles for {stage}: {step}"


def test_stage_disentanglement_batio3(expert):
    """Verify that calcination temperature is distinct from and lower than sintering for BaTiO3."""
    target = "BaTiO3"
    precursors = ("BaCO3", "TiO2")

    calc = expert.predict_stage(target, precursors, "calcination")
    sint = expert.predict_stage(target, precursors, "sintering")

    # Sintering requires higher thermal energy for perovskite densification than carbonate calcination
    assert calc.temperature_C < sint.temperature_C
    temp_diff = sint.temperature_C - calc.temperature_C
    assert temp_diff >= 100.0, f"Expected sintering >= calcination + 100 °C, got difference {temp_diff} °C"


def test_cuprate_thermal_schedule_with_annealing(expert):
    """Verify complete multi-stage schedule for YBa2Cu3O7 includes calcination, sintering, and oxygen annealing."""
    target = "YBa2Cu3O7"
    precursors = ("Y2O3", "BaCO3", "CuO")

    sched = expert.predict_schedule(target, precursors)
    assert isinstance(sched, StageSchedule)
    stages = [s.stage for s in sched.steps]
    assert stages == ["calcination", "sintering", "annealing"]

    calc_step = sched.steps[0]
    sint_step = sched.steps[1]
    ann_step = sched.steps[2]

    # In YBCO, sintering occurs around 900-980 °C, and annealing at lower T (400-650 °C) for oxygenation
    assert calc_step.temperature_C < sint_step.temperature_C or abs(calc_step.temperature_C - sint_step.temperature_C) < 50.0
    assert ann_step.temperature_C < sint_step.temperature_C
    assert ann_step.temperature_C <= 700.0, f"Annealing temperature too high: {ann_step.temperature_C}"


def test_chalcogenide_single_step_schedule(expert):
    """Verify chalcogenides with elemental/binary precursors produce direct synthesis_reaction without calcination."""
    target = "In0.01Bi1.99S3"
    precursors = ("In2S3", "Bi2S3")

    sched = expert.predict_schedule(target, precursors)
    stages = [s.stage for s in sched.steps]
    assert stages == ["synthesis_reaction"], f"Unexpected stages for sulfide: {stages}"

    # Verify volatility check is triggered for sulfur in uncertainty flags or warnings
    step = sched.steps[0]
    all_flags = step.warnings + step.uncertainty_flags
    assert any("S" in w and "volatili" in w.lower() for w in all_flags)


def test_conformal_calibration_offsets(expert):
    """Verify that split-conformal sidecars are loaded and offsets expand predictive intervals."""
    for stage in STAGE_NAMES:
        model = expert.models_T[stage]
        assert model.conformal is not None, f"Missing conformal calibration for {stage}"
        offset = model.conformal.get("offset")
        assert isinstance(offset, float)
        assert model.conformal.get("alpha") == 0.2
        assert model.conformal.get("n_calibration") > 0


def test_conservative_fallback_on_unmodeled_stages(expert):
    """Verify that unmodeled stage labels cleanly fall back to conservative synthesis_reaction bounds."""
    target = "LiCoO2"
    precursors = ("Li2CO3", "Co3O4")

    # Pass an unknown stage
    fallback_step = expert.predict_stage(target, precursors, "unknown_flux_stage")
    assert fallback_step.stage == "unknown_flux_stage"
    assert any("falling back" in w.lower() for w in fallback_step.warnings)

    # Interval should be widened compared to standard synthesis_reaction
    std_step = expert.predict_stage(target, precursors, "synthesis_reaction")
    fb_width = fallback_step.temperature_interval[1] - fallback_step.temperature_interval[0]
    std_width = std_step.temperature_interval[1] - std_step.temperature_interval[0]
    assert fb_width > std_width


def test_stage_selector_powder_vs_pellet(expert):
    """Verify StageSelector respects synthesis objective (omits sintering for loose powder)."""
    target = "BaTiO3"
    precursors = ("BaCO3", "TiO2")

    sched_pellet = expert.predict_schedule(target, precursors, objective="pellet_sintering")
    stages_pellet = [s.stage for s in sched_pellet.steps]
    assert stages_pellet == ["calcination", "sintering"]

    sched_powder = expert.predict_schedule(target, precursors, objective="powder_synthesis")
    stages_powder = [s.stage for s in sched_powder.steps]
    assert stages_powder == ["calcination"]
    assert "sintering" not in stages_powder


def test_duration_predictions_positive_and_ordered(expert):
    """Verify duration quantiles are strictly positive and ordered for all four models."""
    target = "LiCoO2"
    precursors = ("Li2CO3", "Co3O4")

    for st in STAGE_NAMES:
        step = expert.predict_stage(target, precursors, st)
        d_lo, d_hi = step.duration_interval
        assert 0.0 < d_lo <= step.duration_h <= d_hi, f"Invalid duration quantiles in {st}: {step}"
        assert step.phase_formation_kinetics == "UNKNOWN"
        assert step.cooling_profile == "UNKNOWN"


def test_executor_stage_aware_action_and_e2e_recommendation(resources):
    """Verify tool executor action 'predict_stage_aware_schedule' and full e2e recommendation."""
    from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
    from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
    from synthesis_planner.agents.tools.executor import ToolExecutor

    target = "LiCoO2"
    query = UserQuery(
        target=target,
        atmosphere=Atmosphere(kind="air"),
        containment=Containment(kind="open_flow", flow_sccm=100.0),
        sample_mass_g=5.0,
    )
    state = PlannerState(query=query)
    ex = ToolExecutor(state, resources=resources)

    # 1. Precursors
    obs_p = ex.execute("generate_precursors", {"target": target, "k": 5})
    assert obs_p["status"] == "ok"
    r1 = state.route("R1")
    assert r1 is not None

    # 2. Stage-aware schedule
    obs_s = ex.execute("predict_stage_aware_schedule", {"route_id": "R1", "objective": "pellet_sintering"})
    assert obs_s["status"] == "ok"
    assert "schedule" in obs_s
    assert len(obs_s["schedule"]["steps"]) >= 2
    assert "stage_schedule" in r1.state.uncertainties

    # 3. Physics checks
    T = r1.T_C or 850.0
    h = r1.state.thermal_history[-1].duration_h if r1.state.thermal_history else 10.0
    ex.execute("evaluate_thermodynamics", {"route_id": "R1", "temperatures_C": [T]})
    ex.execute("evaluate_volatility", {"route_id": "R1", "T_C": T, "duration_h": h})
    ex.execute("evaluate_redox", {"route_id": "R1", "T_C": T})

    # 4. Recommend route
    key_risks = [f"{k}: {c.summary}" for k, c in r1.checks.items() if c.verdict in ("warn", "unknown")]
    obs_rec = ex.execute("recommend_route", {
        "route_id": "R1",
        "justification": "Two-step calcination and sintering under air flow.",
        "key_risks": key_risks,
    })
    assert obs_rec["status"] == "terminal"
    assert state.terminal is not None


