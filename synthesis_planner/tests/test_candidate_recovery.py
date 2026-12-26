"""Regression tests for the autonomous physics-guided candidate recovery mechanism.

Verifies:
1. Blocked candidate triggers evaluation of available alternatives.
2. Feasible alternative is selected when supported by existing physics tools.
3. Genuinely infeasible candidate is never approved.
4. UNKNOWN scientific evidence is preserved without automatically causing rejection.
5. Controller terminates within its specified budget.
6. Revised temperatures receive appropriate physical and stage-specific scrutiny.
7. Every emitted recommendation passes the identical final physical guard.
8. Guard-block recovery events are explicitly distinguishable from ordinary first-pass recommendations.
"""

import pytest

from synthesis_planner.agents.schemas.actions import RecommendRouteInput, ReviseHypothesisInput
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment, ThermalStep
from synthesis_planner.agents.state.planner_state import CheckRecord, PlannerState, Route, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.agents.planner.recovery import (
    CandidateRecoveryManager, RecoveryBudgets, canonical_precursor_key,
    deduplicate_routes, prescreen_route
)
from synthesis_planner.evaluation.e2e_benchmark import BenchQuery, audit_route


@pytest.fixture(scope="module")
def shared_resources():
    return Resources()


def test_1_blocked_candidate_triggers_alternative_evaluation(shared_resources):
    """Test that a hard block on candidate 1 triggers evaluation of available alternative candidate 2."""
    q = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)
    rec_mgr = CandidateRecoveryManager(ex, RecoveryBudgets(max_candidate_evaluations=5))

    # Precursor generation produces candidates
    gen_obs = ex.execute("generate_precursors", {"target": "Ba4FeAgS6", "k": 5})
    assert len(st.routes) >= 2
    r1 = st.routes["R1"]

    # Simulate R1 consuming an unsupplied gas (O2) in inert atmosphere to test guard blocking
    r1.reaction["reactants"]["O2"] = 1.0

    # Evaluate R1 which will be hard-blocked due to unsupplied gas
    ex.execute("predict_process_conditions", {"route_id": "R1"})
    T = r1.T_C or 900.0
    h = r1.state.thermal_history[-1].duration_h if r1.state.thermal_history else 10.0
    ex.execute("evaluate_thermodynamics", {"route_id": "R1", "temperatures_C": [T]})
    ex.execute("evaluate_volatility", {"route_id": "R1", "T_C": T, "duration_h": h})
    ex.execute("evaluate_redox", {"route_id": "R1", "T_C": T})

    rec1 = ex.execute("recommend_route", {
        "route_id": "R1",
        "key_risks": ["thermodynamics", "volatility", "redox"],
        "justification": "Initial hypothesis evaluation across mandatory checks."
    })
    assert rec1["status"] == "blocked"
    assert rec1["block_type"] == "HARD_BLOCK"
    assert "R1" in st.hard_blocked_routes

    # Trigger recovery manager
    recovered_obs = rec_mgr.recover(failing_route_id="R1")
    assert recovered_obs is not None
    assert st.terminal is not None
    assert st.terminal["type"] == "recommendation"
    # Alternative R4 (Ag + Ba + Fe + S) was selected
    assert st.terminal["route_id"] != "R1"
    assert "S" in st.terminal["precursors"]


def test_2_feasible_alternative_selected_when_supported_by_physics(shared_resources):
    """Verify that a feasible alternative (R4 in Ba4FeAgS6) is selected and recommended."""
    q = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)
    rec_mgr = CandidateRecoveryManager(ex)

    ex.execute("generate_precursors", {"target": "Ba4FeAgS6", "k": 5})
    # Mark R1 as hard blocked
    st.hard_blocked_routes["R1"] = ["consumes unsupplied gas"]

    rec_obs = rec_mgr.recover(failing_route_id="R1")
    assert rec_obs is not None
    assert st.terminal is not None
    assert st.terminal["type"] == "recommendation"
    assert st.terminal["recovered_from_guard_block"] is True
    assert st.terminal["recovery_details"]["recovered_route_id"] in ("R2", "R3", "R4")


def test_3_genuinely_infeasible_candidate_never_approved(shared_resources):
    """Verify that genuinely infeasible candidates (e.g. ab008 NaMgSi2O5F) are never approved."""
    q = UserQuery(
        target="NaMgSi2O5F",
        atmosphere=Atmosphere(kind="vacuum", pO2_bar=1e-12),
        containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0),
        sample_mass_g=1.0,
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)
    rec_mgr = CandidateRecoveryManager(ex)

    ex.execute("generate_precursors", {"target": "NaMgSi2O5F", "k": 5})
    # Execute recovery across all candidates
    rec_obs = rec_mgr.recover(failing_route_id="R1")
    # All candidates fail either due to unsupplied moisture or guaranteed fluoride volatility loss
    assert rec_obs is None

    # Verify abstention with documented blocker
    abs_obs = rec_mgr.explain_blockers_and_abstain()
    assert abs_obs["status"] == "terminal"
    assert st.terminal["type"] == "abstain"
    assert "mandatory physical constraints" in st.terminal["reason"]


def test_4_unknown_scientific_evidence_preserved_without_rejection(shared_resources):
    """Verify that unknown finite-T thermodynamics (e.g. KVPO4F) is preserved as UNKNOWN and does not cause rejection."""
    q = UserQuery(
        target="KVPO4F",
        atmosphere=Atmosphere(kind="air"),
        containment=Containment(kind="open_flow"),
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)

    # Make route KF + VPO4
    route, why = ex._make_route(["KF", "VPO4"], origin="expert")
    assert route is not None
    ex.execute("predict_process_conditions", {"route_id": route.route_id})
    T = route.T_C or 590.0
    h = route.state.thermal_history[-1].duration_h

    t_obs = ex.execute("evaluate_thermodynamics", {"route_id": route.route_id, "temperatures_C": [T]})
    v_obs = ex.execute("evaluate_volatility", {"route_id": route.route_id, "T_C": T, "duration_h": h})
    r_obs = ex.execute("evaluate_redox", {"route_id": route.route_id, "T_C": T})

    # Assert thermodynamics verdict is unknown (NOT pass and NOT fail)
    assert route.checks["thermodynamics"].verdict == "unknown"

    # Recommend with acknowledged risks
    risks = [f"{k} ({c.verdict}): {c.summary[:100]}" for k, c in route.checks.items() if c.verdict in ("warn", "unknown")]
    rec_obs = ex.execute("recommend_route", {
        "route_id": route.route_id,
        "key_risks": risks,
        "justification": "Ground-state DFT stable phase with unknown finite-T Gibbs energy"
    })
    # Recommendation must be accepted as an acceptable proposal requiring human review
    assert rec_obs["status"] == "terminal"
    assert st.terminal["type"] == "recommendation"
    assert st.terminal["status"] == "PREDICTION_REQUIRES_HUMAN_REVIEW"
    # Ensure UNKNOWN was not converted into PASS
    assert st.terminal["checks"]["thermodynamics"]["verdict"] == "unknown"


def test_5_controller_terminates_within_budget(shared_resources):
    """Verify that recovery manager terminates within its candidate evaluation budget."""
    q = UserQuery(
        target="NaMgSi2O5F",
        atmosphere=Atmosphere(kind="vacuum", pO2_bar=1e-12),
        containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0),
        sample_mass_g=1.0,
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)
    budgets = RecoveryBudgets(max_candidate_evaluations=2)
    rec_mgr = CandidateRecoveryManager(ex, budgets=budgets)

    ex.execute("generate_precursors", {"target": "NaMgSi2O5F", "k": 5})
    rec_obs = rec_mgr.recover(failing_route_id="R1")
    assert rec_obs is None
    # Ensure evaluations did not exceed budget of 2
    assert st.candidate_evaluations_count <= 2


def test_6_revised_temperature_receives_physical_scrutiny(shared_resources):
    """Verify that temperature revisions record kinetic/stage evidence and flag excessive drops as UNKNOWN."""
    q = UserQuery(
        target="Ba0.2Na0.8Ti0.2Nb0.8O3",
        atmosphere=Atmosphere(kind="air"),
        containment=Containment(kind="open_flow"),
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)

    route, why = ex._make_route(["BaCO3", "Na2CO3", "Nb2O5", "TiO2"], origin="expert")
    assert route is not None
    ex.execute("predict_process_conditions", {"route_id": route.route_id})
    orig_T = route.T_C

    # Propose drastic temperature drop to 700 °C (below q10 - 50)
    rev_obs = ex.execute("revise_hypothesis", {
        "route_id": route.route_id,
        "reason": "Lower temperature drastically to suppress volatile loss",
        "new_T_C": 700.0,
        "new_duration_h": 10.0
    })
    assert rev_obs["status"] == "ok"
    new_rid = rev_obs["route_id"]
    new_route = st.route(new_rid)

    # Check that thermal revision metadata was preserved
    unc = new_route.state.uncertainties.get("thermal_revision", {})
    assert unc.get("original_predicted_T_C") == orig_T
    assert unc.get("revised_T_C") == 700.0
    assert unc.get("reason_for_change") == "Lower temperature drastically to suppress volatile loss"

    # Check that kinetics check was explicitly flagged as UNKNOWN due to Tamman rule screening
    assert "kinetics" in new_route.checks
    assert new_route.checks["kinetics"].verdict == "unknown"


def test_7_emitted_recommendation_passes_identical_final_physical_guard(shared_resources):
    """Verify that every recommendation emitted via recovery passes the independent audit_route guard."""
    q = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    st = PlannerState(query=q)
    ex = ToolExecutor(st, shared_resources)
    rec_mgr = CandidateRecoveryManager(ex)

    ex.execute("generate_precursors", {"target": "Ba4FeAgS6", "k": 5})
    st.hard_blocked_routes["R1"] = ["unsupplied gas"]

    rec_obs = rec_mgr.recover(failing_route_id="R1")
    assert rec_obs is not None
    term = st.terminal
    assert term["type"] == "recommendation"

    # Audit the emitted route using independent audit_route
    bq = BenchQuery(qid="test_rec", target="Ba4FeAgS6", family="chalcogenide", query=q,
                    truth_sets=[{"Ag", "Ba", "Fe", "S"}], truth_T_C=1000.0, novel_target=True)
    audit = audit_route(bq, term["precursors"], term["thermal_program"][-1]["T_C"],
                        term["thermal_program"][-1]["duration_h"], shared_resources)
    assert audit["admissible"] is True


def test_8_guard_block_recovery_events_distinguishable(shared_resources):
    """Verify that recovery recommendations are explicitly tagged and distinguishable from first-pass recommendations."""
    # First-pass recommendation
    q1 = UserQuery(
        target="Ba0.2Na0.8Ti0.2Nb0.8O3",
        atmosphere=Atmosphere(kind="air"),
        containment=Containment(kind="open_flow"),
    )
    st1 = PlannerState(query=q1)
    ex1 = ToolExecutor(st1, shared_resources)
    r1, _ = ex1._make_route(["BaCO3", "Na2CO3", "Nb2O5", "TiO2"], origin="expert")
    ex1.execute("predict_process_conditions", {"route_id": r1.route_id})
    T = r1.T_C or 950.0
    ex1.execute("evaluate_thermodynamics", {"route_id": r1.route_id, "temperatures_C": [T]})
    ex1.execute("evaluate_volatility", {"route_id": r1.route_id, "T_C": T, "duration_h": 6.0})
    ex1.execute("evaluate_redox", {"route_id": r1.route_id, "T_C": T})

    risks1 = [f"{k} ({c.verdict}): {c.summary[:100]}" for k, c in r1.checks.items() if c.verdict in ("warn", "unknown")]
    rec1 = ex1.execute("recommend_route", {
        "route_id": r1.route_id,
        "key_risks": risks1,
        "justification": "First pass recommendation with sound physics evaluation."
    })
    assert rec1["status"] in ("ok", "terminal")
    assert st1.terminal["recovered_from_guard_block"] is False
    assert st1.terminal["recovery_details"] is None

    # Recovery recommendation
    q2 = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    st2 = PlannerState(query=q2)
    ex2 = ToolExecutor(st2, shared_resources)
    rec_mgr2 = CandidateRecoveryManager(ex2)
    ex2.execute("generate_precursors", {"target": "Ba4FeAgS6", "k": 5})
    st2.hard_blocked_routes["R1"] = ["unsupplied gas"]
    rec_mgr2.recover(failing_route_id="R1")

    assert st2.terminal["recovered_from_guard_block"] is True
    assert st2.terminal["recovery_details"] is not None
    assert st2.terminal["recovery_details"]["recovered_route_id"] in ("R2", "R3", "R4")
