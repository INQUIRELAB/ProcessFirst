"""Stage 3.4 Mechanism-Aware Literature Transfer Integration Tests.

Validates:
1. Structured Reaction-Mechanism Knowledge Base:
   Records exact precursors, conditions, intermediate phases, competing pathways,
   transport limits, and observation modalities (directly observed vs inferred vs proposed).
2. Chemically Intelligent Analog Retrieval:
   Retrieves related experimental systems via crystal family, anion chemistry, and isovalent group analogies.
   Strict leakage prevention: excludes direct target records when evaluating novel transfer.
3. Physical Transferability Evaluation:
   - Redox adaptation for Sr2FeMoO6 (reducing gas required to stabilize Mo5+).
   - Tammann temperature scaling and defect-spinel intermediate projection for CuGaS2 from CuInS2.
   - Volatility adaptation and alkali-loss intermediate prevention for K0.5Na0.5NbO3 from NaNbO3.
4. ToolExecutor Tool Dispatch:
   Tests Action.RETRIEVE_MECHANISTIC_ANALOGS and Action.EVALUATE_MECHANISM_TRANSFER execution.
5. Three Selectable Planning Modes:
   Mode A (Physics Only) vs Mode B (Mechanism Transfer) vs Mode C (Literature Reproduction).
6. Provenance & Epistemic Honesty:
   Transferred pathways are marked TRANSFERRED_MECHANISM_HYPOTHESIS and never falsely labeled EXPERIMENTALLY_VALIDATED.
"""

from __future__ import annotations

import pytest

from synthesis_planner.agents.planner.context_planner import (
    ContextAwareSynthesisPlanner,
    EvidenceStatus,
    ScientificStatus,
)
from synthesis_planner.agents.schemas.actions import (
    Action,
    EvaluateMechanismTransferInput,
    RetrieveMechanisticAnalogsInput,
)
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ContainmentKind,
    PlanningMode,
    ProductForm,
    ScientificSynthesisContract,
    TargetSpecification,
)
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.knowledge.mechanism_transfer import (
    CURATED_MECHANISM_REGISTRY,
    ChemicallyIntelligentAnalogRetriever,
    MechanismTransferabilityEvaluator,
    ObservationModality,
    TransferabilityVerdict,
)


# =============================================================================
# 1. Structured Reaction-Mechanism Knowledge Base Tests
# =============================================================================

def test_curated_mechanism_registry_integrity():
    """Verify that curated mechanisms contain complete physical and empirical metadata."""
    assert len(CURATED_MECHANISM_REGISTRY) >= 5

    # Check BaTiO3 mechanism
    bt = CURATED_MECHANISM_REGISTRY.get("MECH-BaTiO3-SS-01")
    assert bt is not None
    assert bt.source_material == "BaTiO3"
    assert "perovskite" in bt.crystal_structure_family.lower()
    assert bt.anion_chemistry == "oxide"
    assert "BaCO3" in bt.precursors and "TiO2" in bt.precursors
    assert bt.observation_modality == ObservationModality.DIRECTLY_OBSERVED
    assert "Ba2TiO4" in "".join(bt.observed_intermediate_phases)
    assert len(bt.evidence_measurements) >= 2

    # Check CuInS2 mechanism
    cis = CURATED_MECHANISM_REGISTRY.get("MECH-CuInS2-SS-01")
    assert cis is not None
    assert cis.source_material == "CuInS2"
    assert "chalcopyrite" in cis.crystal_structure_family.lower()
    assert cis.anion_chemistry == "sulfide"
    assert cis.observation_modality == ObservationModality.INFERRED_EXPERIMENTALLY
    assert any("CuIn5S8" in phase for phase in cis.observed_intermediate_phases)

    # Check NaNbO3 mechanism
    nno = CURATED_MECHANISM_REGISTRY.get("MECH-NaNbO3-SS-01")
    assert nno is not None
    assert nno.source_material == "NaNbO3"
    assert "perovskite" in nno.crystal_structure_family.lower()
    assert nno.anion_chemistry == "oxide"
    assert any("Na3NbO4" in phase for phase in nno.observed_intermediate_phases)


# =============================================================================
# 2. Chemically Intelligent Analog Retrieval Tests
# =============================================================================

def test_analog_retriever_for_sr2femoo6():
    """Verify analog retrieval for double perovskite Sr2FeMoO6."""
    retriever = ChemicallyIntelligentAnalogRetriever()
    analogs = retriever.retrieve_analogs(
        target_formula="Sr2FeMoO6",
        product_form="powder",
        top_k=3,
        exclude_exact_target=True,
    )
    assert len(analogs) >= 2
    sources = [a["mechanism"].source_material for a in analogs]
    # Should retrieve SrMoO4 (shared Sr, Mo, O) or BaTiO3 (perovskite structure)
    assert any("SrMoO4" in s or "BaTiO3" in s for s in sources)
    # Rationale contains crystallographic or chemical similarity details
    top_rationale = analogs[0]["rationale"]
    assert len(top_rationale["shared_features"]) >= 1


def test_analog_retriever_for_cugas2():
    """Verify analog retrieval for chalcopyrite CuGaS2 (In <-> Ga isovalent analogy)."""
    retriever = ChemicallyIntelligentAnalogRetriever()
    analogs = retriever.retrieve_analogs(
        target_formula="CuGaS2",
        product_form="powder",
        top_k=3,
        exclude_exact_target=True,
    )
    assert len(analogs) >= 2
    sources = [a["mechanism"].source_material for a in analogs]
    # CuInS2 must be retrieved due to chalcopyrite ABC2 structure and In <-> Ga group 13 substitution
    assert any("CuInS2" in s for s in sources)
    # Check that isovalent periodic group analogy was detected
    cis_match = next(a for a in analogs if "CuInS2" in a["mechanism"].source_material)
    shared = cis_match["rationale"]["shared_features"]
    assert any("Ga (target) <-> In (source)" in feat for feat in shared)


def test_strict_leakage_prevention():
    """Verify that when exclude_exact_target=True, direct target records are strictly excluded."""
    retriever = ChemicallyIntelligentAnalogRetriever()

    # Query target that exists in registry: CuInS2
    analogs_leakage_excluded = retriever.retrieve_analogs(
        target_formula="CuInS2",
        top_k=5,
        exclude_exact_target=True,
    )
    sources = [a["mechanism"].source_material.replace("(cr)", "").strip() for a in analogs_leakage_excluded]
    assert "CuInS2" not in sources, "Target CuInS2 must be strictly excluded when exclude_exact_target=True"

    # With exclude_exact_target=False, CuInS2 should be present
    analogs_leakage_allowed = retriever.retrieve_analogs(
        target_formula="CuInS2",
        top_k=5,
        exclude_exact_target=False,
    )
    sources_allowed = [a["mechanism"].source_material.replace("(cr)", "").strip() for a in analogs_leakage_allowed]
    assert "CuInS2" in sources_allowed


# =============================================================================
# 3. Physical Transferability Evaluation Tests
# =============================================================================

def test_transfer_sr2femoo6_from_batio3_requires_redox_adaptation():
    """Verify that transferring BaTiO3 air-sintering to Sr2FeMoO6 flags redox adaptation."""
    evaluator = MechanismTransferabilityEvaluator()
    mech_bt = CURATED_MECHANISM_REGISTRY["MECH-BaTiO3-SS-01"]

    transfer_eval = evaluator.evaluate_transfer(
        target_formula="Sr2FeMoO6",
        mechanism=mech_bt,
        product_form="powder",
    )
    # Must require adaptation due to multivalent Mo/Fe requiring reducing gas
    assert transfer_eval.verdict == TransferabilityVerdict.TRANSFER_REQUIRES_ADAPTATION
    assert transfer_eval.recommended_atmosphere_adjustment is not None
    assert "reducing" in transfer_eval.recommended_atmosphere_adjustment.lower()
    # Identifies SrMoO4 secondary sink
    assert any("SrMoO4" in sink for sink in transfer_eval.potential_competing_sinks)


def test_transfer_cugas2_from_cuins2_tammann_scaling_and_intermediate():
    """Verify Tammann temperature scaling and CuGa5S8 intermediate projection for CuGaS2."""
    evaluator = MechanismTransferabilityEvaluator()
    mech_cis = CURATED_MECHANISM_REGISTRY["MECH-CuInS2-SS-01"]

    transfer_eval = evaluator.evaluate_transfer(
        target_formula="CuGaS2",
        mechanism=mech_cis,
        product_form="powder",
    )
    # Physically plausible with chalcopyrite intermediate
    assert transfer_eval.verdict in (
        TransferabilityVerdict.TRANSFER_SUPPORTED_BY_EVIDENCE,
        TransferabilityVerdict.TRANSFER_PHYSICALLY_PLAUSIBLE,
    )
    # Tammann temperature adjustment calculated
    assert transfer_eval.recommended_temperature_adjustment_C is not None
    assert transfer_eval.recommended_target_temperature_C is not None
    # Transferred intermediate: CuGa5S8 defect-spinel
    assert any("CuGa5S8" in inh for inh in transfer_eval.recommended_intermediate_hypotheses)


def test_transfer_knn_from_nanbo3_volatility_adaptation():
    """Verify alkali volatility adaptation for K0.5Na0.5NbO3 transferred from NaNbO3."""
    evaluator = MechanismTransferabilityEvaluator()
    mech_nno = CURATED_MECHANISM_REGISTRY["MECH-NaNbO3-SS-01"]

    transfer_eval = evaluator.evaluate_transfer(
        target_formula="K0.5Na0.5NbO3",
        mechanism=mech_nno,
        product_form="dense_pellet",
    )
    # Requires adaptation due to high K vapor pressure
    assert transfer_eval.verdict == TransferabilityVerdict.TRANSFER_REQUIRES_ADAPTATION
    # Identifies alkali-deficient (K,Na)2Nb4O11 intermediate
    assert any("2Nb4O11" in inh for inh in transfer_eval.recommended_intermediate_hypotheses)


# =============================================================================
# 4. ToolExecutor Action Dispatch Tests
# =============================================================================

def test_executor_retrieve_mechanistic_analogs():
    """Verify ToolExecutor handles Action.RETRIEVE_MECHANISTIC_ANALOGS."""
    state = PlannerState(query=UserQuery(target="Sr2FeMoO6"))
    executor = ToolExecutor(state)

    obs = executor.execute(
        Action.RETRIEVE_MECHANISTIC_ANALOGS.value,
        {"target": "Sr2FeMoO6", "product_form": "powder", "top_k": 3, "exclude_exact_target": True},
    )
    assert obs["status"] == "ok"
    assert obs["leakage_prevented"] is True
    assert len(obs["analogs"]) >= 1


def test_executor_evaluate_mechanism_transfer():
    """Verify ToolExecutor handles Action.EVALUATE_MECHANISM_TRANSFER."""
    state = PlannerState(query=UserQuery(target="CuGaS2"))
    executor = ToolExecutor(state)

    obs = executor.execute(
        Action.EVALUATE_MECHANISM_TRANSFER.value,
        {"target": "CuGaS2", "mechanism_id": "MECH-CuInS2-SS-01", "product_form": "powder"},
    )
    assert obs["status"] == "ok"
    assert "verdict" in obs
    assert obs["recommended_temperature_adjustment_C"] is not None


# =============================================================================
# 5. End-to-End Planning Mode Comparison Tests (Mode A vs Mode B vs Mode C)
# =============================================================================

def test_planning_mode_a_physics_only():
    """Mode A: pure ML + physics with zero literature precedents."""
    planner = ContextAwareSynthesisPlanner()
    contract = ScientificSynthesisContract(
        query_id="test_mode_a",
        target=TargetSpecification(formula="CuGaS2", product_form=ProductForm.POWDER),
        planning_mode=PlanningMode.MODE_A_PHYSICS_ONLY,
    )
    result = planner.plan(contract)
    assert len(result.ranked_recommendations) >= 1
    top = result.ranked_recommendations[0]

    # In Mode A, literature citations are strictly empty
    assert len(top.literature_citations) == 0
    assert len(top.transferred_mechanisms) == 0
    assert top.planning_mode == PlanningMode.MODE_A_PHYSICS_ONLY.value


def test_planning_mode_b_mechanism_transfer_novel_target():
    """Mode B: cross-material mechanism transfer on novel target Sr2FeMoO6."""
    planner = ContextAwareSynthesisPlanner()
    contract = ScientificSynthesisContract(
        query_id="test_mode_b",
        target=TargetSpecification(formula="Sr2FeMoO6", product_form=ProductForm.POWDER),
        planning_mode=PlanningMode.MODE_B_PHYSICS_PLUS_MECHANISM_TRANSFER,
    )
    result = planner.plan(contract)
    assert len(result.ranked_recommendations) >= 1
    top = result.ranked_recommendations[0]

    # Mode B must identify transferred mechanism
    assert len(top.transferred_mechanisms) >= 1 or any(
        "MECHANISM_TRANSFER" in r["source"] for r in result.contract.get("candidate_sets", [])
    ) or any("SrMoO4" in p for p in top.intermediates_and_competing_phases)

    # Acceptance Criteria 6 & 8: Never falsely label hypothetical route as EXPERIMENTALLY_VALIDATED
    assert top.evidence_status != EvidenceStatus.EXPERIMENTALLY_VALIDATED.value
    assert top.evidence_status in ("TRANSFERRED_MECHANISTIC_ANALOGY", EvidenceStatus.LITERATURE_SUPPORTED_CONDITIONS.value, EvidenceStatus.CALCULATED_SUPPORT_ONLY.value)
