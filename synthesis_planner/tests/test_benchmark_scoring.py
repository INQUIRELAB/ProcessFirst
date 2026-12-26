import pytest

from synthesis_planner.agents.state.planner_state import UserQuery
from synthesis_planner.evaluation.e2e_benchmark import (BenchQuery, literature_agreement, no_guard_counterfactual,
                                                        numeric_grounding, summarise)


def _bq(truth_sets, truth_T=None):
    return BenchQuery("q0", "BaTiO3", "oxide", UserQuery(target="BaTiO3"), truth_sets, truth_T, True)


def test_literature_agreement_uses_any_reported_set_and_reduced_formulas():
    bq = _bq([["BaCO3", "TiO2"], ["BaO", "TiO2"]], 1100.0)
    a = literature_agreement(bq, ["TiO2", "BaCO3"], 1000.0)
    assert a["precursor_exact"] and a["precursor_recall"] == 1.0 and a["abs_T_error_C"] == pytest.approx(100.0)
    b = literature_agreement(bq, ["Ba(NO3)2", "TiO2"], None)
    assert not b["precursor_exact"] and b["precursor_recall"] == pytest.approx(0.5) and "abs_T_error_C" not in b
    assert literature_agreement(bq, [], 900.0) == {}


def test_numeric_grounding_ignores_small_counts_and_matches_within_tolerance():
    g = numeric_grounding("Route R2 at 900 °C, ΔrG -496.2 kJ, 3 checks", ['{"T_C": 900.0, "dG": -496.18}'])
    assert g["n_numbers"] == 2 and g["grounded_fraction"] == 1.0
    assert numeric_grounding("loss 12.5 %", [])["grounded_fraction"] == 0.0
    assert numeric_grounding("no numbers here", ["1"]) == {"n_numbers": 0}


def test_summary_rates_and_counterfactual():
    rows = [{"qid": "a", "outcome": "recommendation", "audit": {"admissible": True},
             "literature": {"precursor_exact": True, "precursor_recall": 1.0}, "steps": 10, "invalid_calls": 1,
             "guard_blocks": 1, "seconds": 5.0,
             "blocked_recommendations": [{"route_id": "R1", "guard_messages": ["redox not evaluated"]}]},
            {"qid": "b", "outcome": "abstain", "steps": 6, "invalid_calls": 0, "guard_blocks": 0, "seconds": 3.0}]
    s = summarise(rows, {"a": {"outcome": "recommendation"}, "b": {"outcome": "recommendation"}})
    assert s["rate_recommendation"]["mean"] == 0.5
    assert s["admissible_over_all_queries"] == 0.5
    assert s["valid_call_rate"] == pytest.approx(1 - 1 / 16)
    assert s["teacher_decision_agreement"]["mean"] == 0.5
    cf = no_guard_counterfactual(rows)
    assert cf["queries_with_blocked_recommendation"] == 1 and cf["rate_unsupported_recommendation_without_guard"] == 0.5
