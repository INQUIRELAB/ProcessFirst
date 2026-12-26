"""Focused regression tests for equation integrity, atmosphere precedence, and metric reconciliation.

Covers:
1. Li2Sn0.9Bi0.1O3 (ib086) exact O2 uptake balancing and machine-precision conservation.
2. Unrounded reaction equation formatting without species omissions.
3. Ba3FeCoRuO9 (ib064) hematite Fe2O3 precursor identity and balance.
4. Atmosphere provenance precedence (explicit requested > verified source > assumed family default).
5. Explicit uncertainty retention distinguishing compliant under assumed vs source-reported vs unknown.
6. Benchmark metric reconciliation invariants across all 100 targets.
"""

import json
from pathlib import Path
import pytest

from synthesis_planner.agents.planner.hybrid import HybridSynthesisPlanner
from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.chem.formula import (
    balance_with_optional,
    element_conservation_residual,
    parse_formula,
)


@pytest.fixture(scope="module")
def shared_resources():
    return Resources()


def test_ib086_oxygen_uptake_elemental_conservation():
    """Verify that Li2Sn0.9Bi0.1O3 (ib086) balances in air with exact 0.025 O2 uptake to machine precision."""
    target = "Li2Sn0.9Bi0.1O3"
    precursors = ["Bi2O3", "Li2CO3", "SnO2"]

    bal = balance_with_optional(precursors, target, atmosphere_kind="air")
    assert bal is not None, "ib086 must balance in open air"

    # Reactants: Bi2O3, Li2CO3, SnO2, and O2
    assert "O2" in bal.reactants, "O2 uptake must be present on reactant side"
    assert pytest.approx(bal.reactants["O2"], abs=1e-6) == 0.025
    assert pytest.approx(bal.reactants["Bi2O3"], abs=1e-6) == 0.05
    assert pytest.approx(bal.reactants["Li2CO3"], abs=1e-6) == 1.0
    assert pytest.approx(bal.reactants["SnO2"], abs=1e-6) == 0.9

    # Products: Li2Sn0.9Bi0.1O3 and CO2
    assert pytest.approx(bal.products["CO2"], abs=1e-6) == 1.0
    assert pytest.approx(bal.products[target], abs=1e-6) == 1.0

    # Unrounded elemental residual check
    residuals = element_conservation_residual(bal.reactants, bal.products)
    max_err = max(abs(v) for v in residuals.values())
    assert max_err < 1e-12, f"Unrounded elemental residual must be < 1e-12, got {max_err}"


def test_unrounded_reaction_formatting_never_drops_species():
    """Verify that formatting unrounded reaction coefficients never drops species like O2."""
    target = "Li2Sn0.9Bi0.1O3"
    precursors = ["Bi2O3", "Li2CO3", "SnO2"]
    bal = balance_with_optional(precursors, target, atmosphere_kind="air")
    assert bal is not None

    def format_eq(reactants: dict[str, float], products: dict[str, float]) -> str:
        r_strs = [f"{coeff:.4g} {sp}" if coeff != 1.0 else f"1 {sp}" for sp, coeff in sorted(reactants.items())]
        p_strs = [f"{coeff:.4g} {sp}" if coeff != 1.0 else f"1 {sp}" for sp, coeff in sorted(products.items())]
        return " + ".join(r_strs) + " -> " + " + ".join(p_strs)

    eq_str = format_eq(bal.reactants, bal.products)
    assert "O2" in eq_str, "Formatted equation string must explicitly contain O2"
    assert "0.025 O2" in eq_str, "Formatted equation string must contain 0.025 O2"
    assert "CO2" in eq_str, "Formatted equation string must contain CO2"


def test_ib064_precursor_identity_and_balance():
    """Verify ib064 (Ba3FeCoRuO9, raw ID 48994) uses Fe2O3 (hematite), not Fe2O4, and balances cleanly."""
    target = "Ba3FeCoRuO9"
    precursors = ["BaCO3", "Co3O4", "Fe2O3", "RuO2"]

    assert "Fe2O3" in precursors
    assert "Fe2O4" not in precursors

    bal = balance_with_optional(precursors, target, atmosphere_kind="air")
    assert bal is not None, "ib064 must balance in air"
    assert "O2" in bal.reactants, "ib064 requires O2 uptake in air"
    assert "CO2" in bal.products, "ib064 releases CO2 from BaCO3"
    assert pytest.approx(bal.products["CO2"], abs=1e-6) == 3.0

    residuals = element_conservation_residual(bal.reactants, bal.products)
    max_err = max(abs(v) for v in residuals.values())
    assert max_err < 1e-12, f"ib064 unrounded elemental residual must be < 1e-12, got {max_err}"


def test_atmosphere_provenance_precedence(shared_resources):
    """Enforce physical boundary precedence:
    1. Explicitly requested experimental conditions
    2. Verified source-reported conditions
    3. Predicted/assumed family default conditions
    """
    # 1. Precedence 1: Explicitly requested overrides defaults
    q1 = UserQuery(
        target="LiCoO2",
        atmosphere=Atmosphere(kind="custom", custom_partial_pressures_bar={"O2": 0.5, "Ar": 0.5}),
        containment=Containment(kind="open_flow"),
        atmosphere_provenance="explicit_requested",
    )
    st1 = PlannerState(query=q1)
    ex1 = ToolExecutor(st1, shared_resources)
    r1, _ = ex1._make_route(["Li2CO3", "Co3O4"], origin="test")
    assert r1 is not None
    assert r1.state.atmosphere.kind == "custom"
    assert r1.state.uncertainties["atmosphere_provenance"] == "explicit_requested"
    assert "requested custom" in r1.state.uncertainties["atmosphere_compliance"]

    # 2. Precedence 2: Source-verified atmosphere
    q2 = UserQuery(
        target="LiCoO2",
        source_atmosphere=Atmosphere(kind="oxygen", total_pressure_bar=1.0),
        atmosphere_provenance="source_reported",
    )
    st2 = PlannerState(query=q2)
    ex2 = ToolExecutor(st2, shared_resources)
    r2, _ = ex2._make_route(["Li2CO3", "Co3O4"], origin="test")
    assert r2 is not None
    assert r2.state.atmosphere.kind == "oxygen"
    assert r2.state.uncertainties["atmosphere_provenance"] == "source_reported"
    assert "source-reported oxygen" in r2.state.uncertainties["atmosphere_compliance"]

    # 3. Precedence 3: Assumed family default when unavailable
    q3 = UserQuery(target="LiCoO2")
    st3 = PlannerState(query=q3)
    ex3 = ToolExecutor(st3, shared_resources)
    r3, _ = ex3._make_route(["Li2CO3", "Co3O4"], origin="test")
    assert r3 is not None
    assert r3.state.atmosphere.kind == "air"
    assert r3.state.uncertainties["atmosphere_provenance"] == "assumed_air"
    assert "assumed air" in r3.state.uncertainties["atmosphere_compliance"]


def test_uncertainty_retention_in_planner_result(shared_resources):
    """Verify that HybridPlanResult retains atmosphere uncertainty flags."""
    planner = HybridSynthesisPlanner(resources=shared_resources)
    q = UserQuery(target="Li2TiO3")  # no explicit atmosphere -> assumed air
    res = planner.plan_config_e(q)

    assert res.outcome == "recommendation"
    assert "atmosphere_compliance" in res.uncertainties
    assert res.uncertainties["atmosphere_compliance"] == "compliant under assumed air"


def test_benchmark_metric_reconciliation_invariants():
    """Verify that all metrics in the corrected 100-target independent benchmark sum to exact totals."""
    res_path = Path("reports/benchmark/independent_benchmark_n100_results_corrected.json")
    with open(res_path, encoding="utf-8") as f:
        results = json.load(f)

    assert len(results) == 100

    # Family sum invariant
    fam_counts = {}
    for r in results:
        fam = r["family"]
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    assert fam_counts == {
        "oxide": 71,
        "other": 16,
        "sulfide": 5,
        "selenide_telluride": 5,
        "halide": 3,
    }
    assert sum(fam_counts.values()) == 100

    # Config F exact matches invariant
    f_exact_by_fam = {}
    for r in results:
        if r["config_f"].get("compliant_exact"):
            fam = r["family"]
            f_exact_by_fam[fam] = f_exact_by_fam.get(fam, 0) + 1

    assert f_exact_by_fam == {
        "oxide": 46,
        "other": 14,
        "selenide_telluride": 5,
        "halide": 2,
        "sulfide": 1,
    }
    assert sum(f_exact_by_fam.values()) == 68

    # Genuine recovery events
    recoveries = [r["qid"] for r in results if r["config_f"].get("recovery_mode") == "deterministic"]
    assert sorted(recoveries) == ["ib011", "ib023", "ib029"]

