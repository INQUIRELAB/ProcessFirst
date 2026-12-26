"""Unit and regression tests for the Conditional Hybrid Synthesis Planner (Configurations E, F, G).

Verifies:
1. Configuration E evaluates R1 only and returns guard_blocked upon hard block (zero LLM calls).
2. Configuration F recovers viable alternative deterministically without LLM calls.
3. Configuration F cleanly abstains when all candidates fail mandatory constraints.
4. Configuration G resolves recoverable targets via deterministic path with zero LLM calls.
5. Configuration G invokes LLM-assisted recovery only when deterministic recovery is exhausted.
6. Configuration G rejects LLM proposals that violate elemental balance or physical constraints.
7. Wall-clock timing breakdown is recorded end-to-end across all execution stages.
"""

import pytest
from unittest.mock import MagicMock

from synthesis_planner.agents.state.physical_state import Atmosphere, Containment
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.agents.planner.recovery import CandidateRecoveryManager
from synthesis_planner.agents.planner.hybrid import HybridSynthesisPlanner, HybridPlanResult
from synthesis_planner.evaluation.e2e_benchmark import BenchQuery


@pytest.fixture(scope="module")
def shared_resources():
    res = Resources()
    # The hybrid recovery benchmark tests specifically evaluate recovery from
    # suboptimal baseline candidate proposals (where R1 is guard-blocked)
    from synthesis_planner.models.precursors.element_selector import ElementSelectorModel
    from synthesis_planner.paths import CHECKPOINT_DIR
    d = CHECKPOINT_DIR / "precursors" / "element_selector_target"
    if (d / "element_selector.pt").exists():
        res.__dict__["precursor_model"] = ElementSelectorModel.load(d)
    return res


def test_config_e_static_baseline_blocks_without_recovery(shared_resources):
    """Configuration E should evaluate R1 only and stop with guard_blocked on failure."""
    planner = HybridSynthesisPlanner(resources=shared_resources)
    q = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    res = planner.plan_config_e(q)

    assert res.config == "E"
    assert res.first_pass_success is False
    assert res.outcome == "guard_blocked"
    assert res.recovery_mode == "none"
    assert res.llm_calls_count == 0
    assert res.total_seconds > 0.0
    assert "precursor_generation" in res.breakdown_seconds
    assert "first_pass_guard" in res.breakdown_seconds


def test_config_f_deterministic_recovery_recovers_alternative(shared_resources):
    """Configuration F should recover R4 (Ag+Ba+Fe+S) deterministically with 0 LLM calls."""
    planner = HybridSynthesisPlanner(resources=shared_resources)
    q = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    res = planner.plan_config_f(q)

    assert res.config == "F"
    assert res.first_pass_success is False
    assert res.deterministic_recovery_success is True
    assert res.outcome == "recommendation"
    assert res.recovery_mode == "deterministic"
    assert set(res.precursors) in ({"Ag", "Ba", "Fe", "S"}, {"Ag", "BaS", "Fe", "S"})
    assert res.llm_calls_count == 0
    assert "deterministic_recovery" in res.breakdown_seconds


def test_config_f_deterministic_recovery_abstains_on_infeasible(shared_resources):
    """Configuration F cleanly abstains when all candidates fail mandatory constraints."""
    planner = HybridSynthesisPlanner(resources=shared_resources)
    q = UserQuery(
        target="NaMgSi2O5F",
        atmosphere=Atmosphere(kind="vacuum", pO2_bar=1e-12),
        containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0),
        sample_mass_g=1.0,
    )
    res = planner.plan_config_f(q)

    assert res.config == "F"
    assert res.first_pass_success is False
    assert res.deterministic_recovery_success is False
    assert res.outcome == "abstain"
    assert res.recovery_mode == "failed"
    assert res.llm_calls_count == 0
    assert len(res.hard_blocked_routes) >= 1


def test_config_g_skips_llm_when_deterministic_recovery_succeeds(shared_resources):
    """Configuration G should NOT call the LLM if deterministic recovery succeeds."""
    mock_llm = MagicMock()
    planner = HybridSynthesisPlanner(resources=shared_resources, llm=mock_llm)
    q = UserQuery(
        target="Ba4FeAgS6",
        atmosphere=Atmosphere(kind="inert"),
        containment=Containment(kind="sealed_ampoule"),
    )
    res = planner.plan_config_g(q)

    assert res.config == "G"
    assert res.outcome == "recommendation"
    assert res.recovery_mode == "deterministic"
    assert res.llm_calls_count == 0
    mock_llm.generate.assert_not_called()


def test_config_g_calls_llm_only_when_deterministic_recovery_fails(shared_resources):
    """Configuration G should call LLM once when deterministic recovery fails."""
    mock_llm = MagicMock()
    mock_record = MagicMock()
    mock_record.prompt_tokens = 150
    mock_record.completion_tokens = 45
    # LLM decides to abstain because constraints cannot be met
    mock_record.text = '{"decision": "abstain", "justification": "Fluoride loss cannot be mitigated in vacuum sealed ampoule."}'
    mock_llm.generate.return_value = mock_record

    planner = HybridSynthesisPlanner(resources=shared_resources, llm=mock_llm)
    q = UserQuery(
        target="NaMgSi2O5F",
        atmosphere=Atmosphere(kind="vacuum", pO2_bar=1e-12),
        containment=Containment(kind="sealed_ampoule", ampoule_volume_cm3=10.0),
        sample_mass_g=1.0,
    )
    res = planner.plan_config_g(q)

    assert res.config == "G"
    assert res.outcome == "abstain"
    assert res.recovery_mode == "failed"
    assert res.llm_calls_count == 1
    assert res.prompt_tokens == 150
    assert res.completion_tokens == 45
    mock_llm.generate.assert_called_once()


def test_config_g_accepts_valid_llm_proposal(shared_resources):
    """Configuration G accepts an LLM proposal that passes all mandatory physical checks."""
    mock_llm = MagicMock()
    mock_record = MagicMock()
    mock_record.prompt_tokens = 160
    mock_record.completion_tokens = 50
    # Synthetic scenario: propose a valid oxide precursor set
    mock_record.text = '{"decision": "recommend", "precursors": ["BaO", "TiO2"], "T_C": 1050.0, "duration_h": 8.0, "justification": "Direct solid-state synthesis of barium titanate from oxide precursors."}'
    mock_llm.generate.return_value = mock_record

    planner = HybridSynthesisPlanner(resources=shared_resources, llm=mock_llm)
    q = UserQuery(
        target="BaTiO3",
        atmosphere=Atmosphere(kind="air"),
        containment=Containment(kind="open_flow"),
        sample_mass_g=2.0,
    )
    # Trigger LLM recovery directly
    state = PlannerState(query=q)
    ex = ToolExecutor(state, shared_resources)
    rec_mgr = CandidateRecoveryManager(ex)
    llm_res = planner._attempt_llm_recovery(q, state, ex, rec_mgr)

    assert llm_res["success"] is True
    assert state.terminal is not None
    assert state.terminal["type"] == "recommendation"
    assert set(state.terminal["precursors"]) == {"BaO", "TiO2"}


def test_config_g_rejects_unbalanced_llm_proposal(shared_resources):
    """Configuration G must reject an LLM proposal that fails elemental balance."""
    mock_llm = MagicMock()
    mock_record = MagicMock()
    mock_record.prompt_tokens = 120
    mock_record.completion_tokens = 30
    # Missing titanium!
    mock_record.text = '{"decision": "recommend", "precursors": ["BaCO3", "Al2O3"], "T_C": 1000.0, "duration_h": 6.0, "justification": "Incorrect precursor mixture."}'
    mock_llm.generate.return_value = mock_record

    planner = HybridSynthesisPlanner(resources=shared_resources, llm=mock_llm)
    q = UserQuery(
        target="BaTiO3",
        atmosphere=Atmosphere(kind="air"),
        containment=Containment(kind="open_flow"),
    )
    state = PlannerState(query=q)
    ex = ToolExecutor(state, shared_resources)
    rec_mgr = CandidateRecoveryManager(ex)
    llm_res = planner._attempt_llm_recovery(q, state, ex, rec_mgr)

    assert llm_res["success"] is False
    assert state.terminal is not None
    assert state.terminal["type"] == "abstain"
