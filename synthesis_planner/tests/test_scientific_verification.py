"""Regression tests for scientific verification of chemical formulas, balancing, and physical guards."""

import pytest
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.chem.formula import balance_with_optional, try_parse

pytestmark = pytest.mark.data


def _executor(**q):
    st = PlannerState(query=UserQuery(**q))
    return st, ToolExecutor(st, resources=None)


def test_mgnbo6_unphysical_oxidation_state_warns_in_redox():
    """MgNbO6 has no neutral oxidation state combination (Nb would need +10).

    The redox tool must warn rather than silently claiming consistency.
    """
    st, ex = _executor(target="MgNbO6", atmosphere=Atmosphere(kind="air"))
    route, why = ex._make_route(["MgO", "Nb2O5"], origin="test")
    assert route is not None, why
    o = ex.execute("evaluate_redox", {"route_id": route.route_id, "T_C": 1100})
    assert o["verdict"] == "warn"
    assert "no chemically valid neutral oxidation state assignment" in o["summary"]


def test_mgnb2o6_physical_columbite_passes_redox():
    """Real columbite MgNb2O6 has Mg(+2) and Nb(+5) and passes redox in air at 1100 °C."""
    st, ex = _executor(target="MgNb2O6", atmosphere=Atmosphere(kind="air"))
    route, why = ex._make_route(["MgO", "Nb2O5"], origin="test")
    assert route is not None, why
    o = ex.execute("evaluate_redox", {"route_id": route.route_id, "T_C": 1100})
    assert o["verdict"] == "pass"
    assert "binary predominance consistent with target oxidation states" in o["summary"]


def test_fractional_composition_reaction_balancing():
    """Fractional compositions can be balanced with exact rational coefficients.

    The balancing engine must not reject valid routes simply because coefficients are non-integers.
    """
    target = "Li1.4Mn0.61Al0.03Co0.18Ni0.18O2.4"
    precs = ["Al2O3", "Co3O4", "LiHO", "MnO2", "NiO"]
    bal = balance_with_optional(precs, target)
    assert bal is not None
    assert abs(bal.reactants["Al2O3"] - 0.015) < 1e-6
    assert abs(bal.reactants["Co3O4"] - 0.06) < 1e-6
    assert abs(bal.reactants["LiHO"] - 1.4) < 1e-6
    assert abs(bal.reactants["MnO2"] - 0.61) < 1e-6
    assert abs(bal.reactants["NiO"] - 0.18) < 1e-6
    assert bal.max_element_residual < 1e-6


def test_co2o3_vs_co3o4_distinct_chemical_precursors():
    """Co2O3 and Co3O4 must be treated as chemically distinct compounds with distinct reduced formulas."""
    p1, _ = try_parse("Co2O3")
    p2, _ = try_parse("Co3O4")
    assert p1 is not None and p2 is not None
    assert p1.reduced != p2.reduced
    assert p1.reduced == "Co2O3"
    assert p2.reduced == "Co3O4"

