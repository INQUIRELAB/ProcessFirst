"""The recommendation guard and physics coupling, exercised without the learned experts."""

import pytest

from synthesis_planner.agents.schemas.actions import Action
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor

pytestmark = pytest.mark.data


def _executor(**q):
    st = PlannerState(query=UserQuery(**q))
    return st, ToolExecutor(st, resources=None)


def test_recommend_blocked_until_mandatory_checks_done():
    st, ex = _executor(target="Fe2O3", atmosphere=Atmosphere(kind="air"),
                       containment=Containment(kind="static_open", exposed_area_cm2=2.0), sample_mass_g=5.0)
    route, why = ex._make_route(["Fe"], origin="test")
    assert route is not None, why
    rid = route.route_id
    obs = ex.execute("recommend_route", {"route_id": rid, "justification": "Iron oxidation in air is straightforward."})
    assert obs["status"] == "blocked"
    assert any("temperature program" in m for m in obs["guard_messages"])
    obs = ex.execute("revise_hypothesis", {"route_id": rid, "reason": "set thermal program", "new_T_C": 900, "new_duration_h": 10})
    rid2 = obs["route_id"]
    for name, args in (("evaluate_thermodynamics", {"route_id": rid2, "temperatures_C": [900]}),
                       ("evaluate_volatility", {"route_id": rid2, "T_C": 900, "duration_h": 10}),
                       ("evaluate_redox", {"route_id": rid2, "T_C": 900})):
        o = ex.execute(name, args)
        assert o["status"] in ("ok", "missing_information"), o
    assert st.routes[rid2].checks["redox"].verdict == "pass"
    assert st.routes[rid2].checks["thermodynamics"].verdict == "pass"
    obs = ex.execute("recommend_route", {"route_id": rid2, "justification": "All mandatory checks pass at 900 C in air.",
                                         "key_risks": ["volatility bounds are upper bounds"]})
    assert obs["status"] == "terminal", obs
    assert st.terminal["status"] == "PREDICTION_REQUIRES_HUMAN_REVIEW"


def test_gas_reactant_must_be_supplied_by_the_environment():
    """Fe + O2 -> Fe2O3 is formable in flowing air but not in an evacuated sealed ampoule."""
    st, ex = _executor(target="Fe2O3", atmosphere=Atmosphere(kind="vacuum", pO2_bar=1e-6),
                       containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0), sample_mass_g=1.0)
    route, _ = ex._make_route(["Fe"], origin="test")
    o = ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "set thermal program",
                                         "new_T_C": 900, "new_duration_h": 10})
    rid = o["route_id"]
    obs = ex.execute("recommend_route", {"route_id": rid, "justification": "Oxidise iron metal to hematite."})
    assert obs["status"] == "blocked", obs
    assert any("consumes ['O2']" in m for m in obs["guard_messages"]), obs["guard_messages"]


def test_redox_check_fails_for_unstable_target():
    st, ex = _executor(target="FeO", atmosphere=Atmosphere(kind="air"))
    route, _ = ex._make_route(["Fe"], origin="test")
    o = ex.execute("evaluate_redox", {"route_id": route.route_id, "T_C": 900})
    assert o["verdict"] == "fail" and "Fe2O3" in o["summary"]


def test_stale_checks_block_recommendation():
    st, ex = _executor(target="Fe2O3", atmosphere=Atmosphere(kind="air"))
    route, _ = ex._make_route(["Fe"], origin="test")
    o = ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "program", "new_T_C": 800, "new_duration_h": 5})
    rid = o["route_id"]
    ex.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [700]})
    obs = ex.execute("recommend_route", {"route_id": rid, "justification": "thermodynamics was evaluated somewhere."})
    assert obs["status"] == "blocked"
    assert any("stale" in m for m in obs["guard_messages"])


def test_disabled_tool_is_refused_and_guard_still_blocks():
    st = PlannerState(query=UserQuery(target="Fe2O3", atmosphere=Atmosphere(kind="air")))
    ex = ToolExecutor(st, resources=None, disabled_tools=frozenset({Action.EVALUATE_REDOX}))
    route, _ = ex._make_route(["Fe"], origin="test")
    o = ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "program", "new_T_C": 900, "new_duration_h": 5})
    rid = o["route_id"]
    assert ex.execute("evaluate_redox", {"route_id": rid, "T_C": 900})["status"] == "tool_disabled"
    ex.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [900]})
    obs = ex.execute("recommend_route", {"route_id": rid, "justification": "redox was not evaluated."})
    assert obs["status"] == "blocked"
    assert any("redox" in m for m in obs["guard_messages"])
    with pytest.raises(ValueError):
        ToolExecutor(st, resources=None, disabled_tools=frozenset({Action.RECOMMEND_ROUTE}))


def test_untabulated_inventory_is_an_acknowledged_unknown_not_a_missing_check():
    """JANAF has no Bi phases: volatility is recorded as 'unknown', and the guard then demands it as a key risk."""
    st, ex = _executor(target="Bi2O3", atmosphere=Atmosphere(kind="air"),
                       containment=Containment(kind="static_open", exposed_area_cm2=2.0), sample_mass_g=1.0)
    route, why = ex._make_route(["Bi"], origin="test")
    assert route is not None, why
    rid = ex.execute("revise_hypothesis", {"route_id": route.route_id, "reason": "program",
                                           "new_T_C": 700, "new_duration_h": 5})["route_id"]
    vol = ex.execute("evaluate_volatility", {"route_id": rid, "T_C": 700, "duration_h": 5})
    assert vol["status"] == "missing_data" and vol["verdict"] == "unknown", vol
    assert st.routes[rid].checks["volatility"].verdict == "unknown"
    ex.execute("evaluate_thermodynamics", {"route_id": rid, "temperatures_C": [700]})
    ex.execute("evaluate_redox", {"route_id": rid, "T_C": 700})
    just = "Oxidation of bismuth metal in flowing air."
    obs = ex.execute("recommend_route", {"route_id": rid, "justification": just})
    assert obs["status"] == "blocked"
    assert any("not acknowledged" in m for m in obs["guard_messages"]), obs["guard_messages"]
    assert not any("volatility not evaluated" in m for m in obs["guard_messages"])
    risks = [f"{k} ({c.verdict})" for k, c in st.routes[rid].checks.items() if c.verdict in ("warn", "unknown")]
    obs = ex.execute("recommend_route", {"route_id": rid, "justification": just, "key_risks": risks})
    assert obs["status"] == "terminal", obs


def test_invalid_arguments_are_reported_not_executed():
    st, ex = _executor(target="Fe2O3")
    obs = ex.execute("evaluate_volatility", {"route_id": "R1", "T_C": "hot"})
    assert obs["status"] == "invalid_arguments"
    obs = ex.execute("make_coffee", {})
    assert obs["status"] == "invalid_action"


def test_sealed_ampoule_guaranteed_loss_applied_to_inventory():
    st, ex = _executor(target="FeS2", atmosphere=Atmosphere(kind="vacuum"),
                       containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0), sample_mass_g=1.0)
    route, why = ex._make_route(["Fe", "S"], origin="test")
    assert route is not None, why
    s0 = route.state.element_inventory_mol["S"]
    o = ex.execute("evaluate_volatility", {"route_id": route.route_id, "T_C": 600, "duration_h": 24})
    assert o["status"] == "ok", o
    assert route.state.element_inventory_mol["S"] < s0
    assert route.state.element_losses_mol["S"] > 0
