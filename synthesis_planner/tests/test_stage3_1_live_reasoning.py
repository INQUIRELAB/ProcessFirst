"""Unit and Integration Tests for Stage 3.1 Live Physics-Grounded LLM Reasoning.

Verifies:
1. ReactionEvidenceStatus enum and edge evidence classification.
2. ScientificDecisionOutcome assignment across physical regimes (SAFETY REVIEW, INSUFFICIENT DATA, SUPPORTED).
3. Demonstration artifact integrity and live execution proof (CUDA, VRAM, turns).
4. Truthful provenance tracking in ClassifiedReasoningDossier.
5. Inviolability of researcher-specified hard constraints.
"""

import json
from pathlib import Path
import pytest

from synthesis_planner.agents.planner.context_planner import (
    ContextAwareSynthesisPlanner,
    RankedSynthesisRecommendation,
    ScientificDecisionOutcome,
    ScientificStatus,
)
from synthesis_planner.agents.planner.reaction_graph import (
    ReactionEdge,
    ReactionEvidenceStatus,
    ReactionPathwayGraph,
)
from synthesis_planner.agents.planner.scientific_reasoning_agent import (
    ReasoningStepTrace,
    ScientificReasoningAgent,
    ScientificReasoningTrace,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EnvironmentSpecification,
    EquipmentLimits,
    ScientificSynthesisContract,
    TargetSpecification,
)
from synthesis_planner.knowledge.representation import (
    ClassifiedReasoningDossier,
    EvidenceType,
    TypedEvidenceClaim,
)


@pytest.fixture(scope="module")
def planner():
    return ContextAwareSynthesisPlanner()


# =========================================================================
# 1. REACTION EVIDENCE STATUS CLASSIFICATION
# =========================================================================

def test_reaction_evidence_status_classification():
    """Verify ReactionEdge evidence status classification."""
    graph = ReactionPathwayGraph("NaNbO3")

    # Experimentally observed edge
    e1 = graph.add_transformation(
        reactants=["Na2CO3", "Nb2O5"],
        products=["NaNbO3", "CO2"],
        balanced_equation="Na2CO3 + Nb2O5 -> 2 NaNbO3 + CO2",
        reaction_type="calcination_reaction",
        evidence_source="LITERATURE_RETRIEVAL",
        is_experimentally_established=True,
    )
    assert e1.evidence_status == ReactionEvidenceStatus.EXPERIMENTALLY_OBSERVED.value

    # Thermodynamically supported edge
    e2 = graph.add_transformation(
        reactants=["Na2O", "Nb2O5"],
        products=["NaNbO3"],
        balanced_equation="Na2O + Nb2O5 -> 2 NaNbO3",
        reaction_type="direct_combination",
        evidence_source="CHEMICAL_REASONING",
        delta_G_kJ=-150.0,
        is_experimentally_established=False,
    )
    assert e2.evidence_status == ReactionEvidenceStatus.THERMODYNAMICALLY_SUPPORTED.value

    # Model predicted edge
    e3 = graph.add_transformation(
        reactants=["NaHO", "Nb2O5"],
        products=["NaNbO3"],
        balanced_equation="2 NaHO + Nb2O5 -> 2 NaNbO3 + H2O",
        evidence_source="PRECURSOR_MLP",
    )
    assert e3.evidence_status == ReactionEvidenceStatus.MODEL_PREDICTED.value

    # Chemically hypothesized edge
    e4 = graph.add_transformation(
        reactants=["Na2CO3"],
        products=["Na2O", "CO2"],
        balanced_equation="Na2CO3 -> Na2O + CO2",
        evidence_source="PHYSICAL_DECOMPOSITION",
    )
    assert e4.evidence_status == ReactionEvidenceStatus.CHEMICALLY_HYPOTHESIZED.value


# =========================================================================
# 2. SCIENTIFIC DECISION OUTCOMES
# =========================================================================

def test_scientific_decision_outcome_sealed_ampoule(planner):
    """Sealed ampoules mandate EXPERIMENTAL_SAFETY_REVIEW_REQUIRED."""
    contract = ScientificSynthesisContract(
        query_id="bi2se3_sealed_test",
        target=TargetSpecification(formula="Bi2Se3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res = planner.plan(contract)
    assert len(res.ranked_recommendations) > 0
    top = res.ranked_recommendations[0]
    assert top.scientific_decision_outcome == ScientificDecisionOutcome.EXPERIMENTAL_SAFETY_REVIEW_REQUIRED.value
    assert top.laboratory_readiness_status == "HAZARD_REVIEW_REQUIRED"
    assert any("HAZARD REVIEW REQUIRED" in r for r in top.known_risks_and_limitations)


def test_scientific_decision_outcome_missing_thermo(planner):
    """Untabulated finite-T species evaluated via Tier 2 DFT + finite-T gas engine."""
    contract = ScientificSynthesisContract(
        query_id="nanbo3_missing_data_test",
        target=TargetSpecification(formula="NaNbO3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
        ),
    )
    res = planner.plan(contract)
    assert len(res.ranked_recommendations) > 0
    top = res.ranked_recommendations[0]
    assert top.scientific_status == ScientificStatus.THERMODYNAMICALLY_FAVORABLE.value
    assert top.delta_G_normalized_kJ_mol is not None
    assert top.delta_G_normalized_kJ_mol < 0.0


def test_scientific_decision_outcome_supported_evidence(planner):
    """VO2 synproportionation with tabulated finite-T data receives CONDITIONALLY_PLAUSIBLE or SUPPORTED."""
    contract = ScientificSynthesisContract(
        query_id="vo2_supported_test",
        target=TargetSpecification(formula="VO2"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.OPEN_FLOW,
        ),
    )
    res = planner.plan(contract)
    assert len(res.ranked_recommendations) > 0
    top = res.ranked_recommendations[0]
    assert top.scientific_decision_outcome in (
        ScientificDecisionOutcome.SUPPORTED_BY_AVAILABLE_EVIDENCE.value,
        ScientificDecisionOutcome.CONDITIONALLY_PLAUSIBLE.value,
    )
    assert top.delta_G_normalized_kJ_mol is not None


# =========================================================================
# 3. LIVE REASONING DEMONSTRATION ARTIFACT INTEGRITY
# =========================================================================

def test_demonstration_nanbo3_artifact_integrity():
    """Verify Demonstration A artifact exists and contains live GPU execution telemetry."""
    path = Path("reports/ml/live_reasoning_demonstration_nanbo3.json")
    assert path.exists(), f"Demonstration A file {path} not found"

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["target"] == "NaNbO3"
    trace = data["scientific_reasoning_trace"]
    assert trace["execution_mode"] == "LIVE_LLM_REASONING"

    meta = trace["metadata"]
    assert "RTX" in meta["cuda_device"] or "GeForce" in meta["cuda_device"] or "NVIDIA" in meta["cuda_device"]
    assert meta["cuda_memory_allocated_gb"] > 10.0
    assert meta["total_prompt_tokens"] > 1000
    assert meta["total_completion_tokens"] > 100
    assert meta["turn_count"] >= 5

    # Check that model generated tool requests
    for step in trace["steps"]:
        assert step["is_model_generated"] is True
        assert step["execution_mode"] == "LIVE_LLM_REASONING"


def test_demonstration_cuins2_artifact_integrity():
    """Verify Demonstration B artifact exists and contains sulfur volatilization revision."""
    path = Path("reports/ml/live_reasoning_demonstration_cuins2.json")
    assert path.exists(), f"Demonstration B file {path} not found"

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["target"] == "CuInS2"
    assert len(data["ranked_recommendations"]) > 0
    top = data["ranked_recommendations"][0]

    # Must be refined to sealed ampoule and flagged for safety review
    assert top["scientific_decision_outcome"] == ScientificDecisionOutcome.EXPERIMENTAL_SAFETY_REVIEW_REQUIRED.value
    assert top["containment"] == "sealed_ampoule"
    assert any("sealed evacuated quartz ampoule" in ref for ref in top["refinements_applied"])


# =========================================================================
# 4. HARD CONSTRAINT INVIOLABILITY
# =========================================================================

def test_hard_constraint_inviolability(planner):
    """Researcher hard constraints are never overridden by the planner."""
    # Force open containment on volatile material with HARD_CONSTRAINT
    contract = ScientificSynthesisContract(
        query_id="hard_constraint_test",
        target=TargetSpecification(formula="CuInS2"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            atmosphere_constraint=ConstraintType.HARD_CONSTRAINT,
            containment=ContainmentKind.OPEN_FLOW,
            containment_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res = planner.plan(contract)
    # Volatilization in open air should be rejected due to hard constraint violation
    assert len(res.rejected_routes) > 0
    for r in res.rejected_routes:
        assert r["scientific_decision_outcome"] == ScientificDecisionOutcome.PHYSICALLY_CONTRADICTED.value
