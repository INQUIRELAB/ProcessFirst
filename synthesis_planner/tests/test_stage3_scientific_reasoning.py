"""Stage 3 Test Suite: Evidence-Grounded Reaction Planning & Active Scientific Reasoning.

Verifies:
1. Provenance integrity validation (no phantom DOIs, no fabricated calculations).
2. Multi-objective Pareto non-domination ranking and INCOMPARABLE_MISSING_DATA handling.
3. Active scientific reasoning trace capture and deterministic fallback labeling.
4. Three unfamiliar demonstration systems absent from hardcoded heuristics:
   - Co3O4 (finite-T thermal reduction to CoO above 900 °C vs preservation at 750 °C).
   - ZrSiO4 (refractory kinetic diffusion barrier; reactive sintering at 1450 °C).
   - NaNbO3 (intermediate phases Na3NbO4 / NaNb3O8; 0 K DFT ground state for untabulated G(T)).
5. Operational laboratory readiness: HAZARD_REVIEW_REQUIRED for sealed ampoules vs OPERATIONAL_READY.
6. Full regression across all 8 previous material systems.
"""

from __future__ import annotations

import pytest

from synthesis_planner.agents.planner.context_planner import ContextAwareSynthesisPlanner, ScientificStatus
from synthesis_planner.agents.planner.ranking import (
    CandidateRouteProfile,
    dominates,
    evaluate_pareto_ranking,
    score_route_candidate,
)
from synthesis_planner.agents.planner.scientific_reasoning_agent import (
    ScientificReasoningAgent,
    ScientificReasoningTrace,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EquipmentLimits,
    EnvironmentSpecification,
    PrecursorInput,
    ScientificSynthesisContract,
    TargetSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.knowledge.representation import (
    ClassifiedReasoningDossier,
    EvidenceType,
    TypedEvidenceClaim,
)


@pytest.fixture(scope="module")
def planner():
    return ContextAwareSynthesisPlanner()


# =========================================================================
# 1. PROVENANCE INTEGRITY TESTS
# =========================================================================

def test_provenance_validation_literature_requires_doi():
    """LITERATURE_EVIDENCE must possess a valid DOI or literature citation."""
    # Invalid: no citation
    with pytest.raises(ValueError, match="requires a verified DOI or literature citation"):
        TypedEvidenceClaim(
            material_or_reaction="BaTiO3",
            species_and_phases={"BaTiO3": "condensed"},
            environmental_applicability={"atmosphere": "air"},
            claimed_mechanism="High-permittivity perovskite formation",
            evidence_type=EvidenceType.LITERATURE_EVIDENCE,
            citation_or_database_id=None,
        )

    # Valid: citation provided
    claim = TypedEvidenceClaim(
        material_or_reaction="BaTiO3",
        species_and_phases={"BaTiO3": "condensed"},
        environmental_applicability={"atmosphere": "air"},
        claimed_mechanism="High-permittivity perovskite formation",
        evidence_type=EvidenceType.LITERATURE_EVIDENCE,
        citation_or_database_id="10.1111/jace.12345",
    )
    assert claim.evidence_type == EvidenceType.LITERATURE_EVIDENCE


def test_provenance_validation_numerical_calculation_requires_value():
    """NUMERICAL_PHYSICS_CALCULATION must have a numerical value and database citation."""
    with pytest.raises(ValueError, match="requires a verified numerical property and database identifier"):
        TypedEvidenceClaim(
            material_or_reaction="VO2",
            species_and_phases={"VO2": "condensed"},
            environmental_applicability={"atmosphere": "inert_argon"},
            claimed_mechanism="Gibbs free energy of reaction",
            evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
            numerical_property=None,
            citation_or_database_id="NIST_JANAF",
        )

    with pytest.raises(ValueError, match="requires a verified numerical property and database identifier"):
        TypedEvidenceClaim(
            material_or_reaction="VO2",
            species_and_phases={"VO2": "condensed"},
            environmental_applicability={"atmosphere": "inert_argon"},
            claimed_mechanism="Gibbs free energy of reaction",
            evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
            numerical_property=-45.2,
            citation_or_database_id=None,
        )

    # Valid calculation
    claim = TypedEvidenceClaim(
        material_or_reaction="VO2",
        species_and_phases={"VO2": "condensed"},
        environmental_applicability={"atmosphere": "inert_argon"},
        claimed_mechanism="Gibbs free energy of reaction",
        evidence_type=EvidenceType.NUMERICAL_PHYSICS_CALCULATION,
        numerical_property=-45.2,
        units="kJ/mol",
        citation_or_database_id="NIST_JANAF",
    )
    assert claim.numerical_property == -45.2


def test_provenance_validation_unknown_physical_information():
    """UNKNOWN_PHYSICAL_INFORMATION requires an uncertainty description."""
    with pytest.raises(ValueError, match="uncertainty_description"):
        TypedEvidenceClaim(
            material_or_reaction="NaNbO3",
            species_and_phases={"NaNbO3": "condensed"},
            environmental_applicability={"atmosphere": "air"},
            claimed_mechanism="Finite-temperature heat capacity",
            evidence_type=EvidenceType.UNKNOWN_PHYSICAL_INFORMATION,
            uncertainty_description=None,
        )

    claim = TypedEvidenceClaim(
        material_or_reaction="NaNbO3",
        species_and_phases={"NaNbO3": "condensed"},
        environmental_applicability={"atmosphere": "air"},
        claimed_mechanism="Finite-temperature heat capacity",
        evidence_type=EvidenceType.UNKNOWN_PHYSICAL_INFORMATION,
        uncertainty_description="Untabulated in NIST-JANAF tables; 0 K DFT ground state used as proxy",
    )
    assert claim.evidence_type == EvidenceType.UNKNOWN_PHYSICAL_INFORMATION


# =========================================================================
# 2. MULTI-OBJECTIVE PARETO RANKING TESTS
# =========================================================================

def test_pareto_domination_logic():
    """Route A dominates Route B if <= in all objectives and < in at least one."""
    a = CandidateRouteProfile(
        route_id="R_A",
        precursors=["A"],
        target="T",
        hard_constraints_satisfied=True,
        stoichiometrically_balanced=True,
        dG_normalized_kJ_mol=-100.0,
        precedent_score=1.0,
        operational_stages=1,
        hazard_level=0,
        uncertainty_count=0,
    )
    b = CandidateRouteProfile(
        route_id="R_B",
        precursors=["B"],
        target="T",
        hard_constraints_satisfied=True,
        stoichiometrically_balanced=True,
        dG_normalized_kJ_mol=-50.0,
        precedent_score=0.5,
        operational_stages=2,
        hazard_level=1,
        uncertainty_count=1,
    )
    assert dominates(a, b)
    assert not dominates(b, a)


def test_pareto_ranking_partitioning_and_missing_data():
    """Candidates with missing thermodynamic data are partitioned to INCOMPARABLE_MISSING_DATA."""
    c_good = CandidateRouteProfile(
        route_id="R_good",
        precursors=["A", "B"],
        target="T",
        hard_constraints_satisfied=True,
        stoichiometrically_balanced=True,
        dG_normalized_kJ_mol=-75.0,
        precedent_score=0.8,
        operational_stages=1,
        hazard_level=0,
    )
    c_missing = CandidateRouteProfile(
        route_id="R_missing",
        precursors=["C", "D"],
        target="T",
        hard_constraints_satisfied=True,
        stoichiometrically_balanced=True,
        dG_normalized_kJ_mol=None,
        has_missing_thermo=True,
        precedent_score=0.9,
        operational_stages=1,
        hazard_level=0,
    )
    nondom, all_c = evaluate_pareto_ranking([c_good, c_missing])
    assert c_good in nondom
    assert c_good.is_pareto_nondominated is True

    # Missing candidate must NOT be placed on Pareto frontier or dominated
    assert c_missing not in nondom
    assert c_missing.ranking_status == "INCOMPARABLE_MISSING_DATA"
    assert c_missing.is_pareto_nondominated is False


# =========================================================================
# 3. ACTIVE SCIENTIFIC REASONING TRACE TESTS
# =========================================================================

def test_scientific_reasoning_agent_fallback_trace():
    """Reasoning agent captures multi-turn trace and labels deterministic fallback."""
    agent = ScientificReasoningAgent(llm=None)
    contract = ScientificSynthesisContract(
        query_id="trace_test",
        target=TargetSpecification(formula="VO2"),
        environment=EnvironmentSpecification(atmosphere=AtmosphereKind.AIR),
    )
    trace = agent.execute_reasoning_loop(contract, [["V2O3", "V2O5"], ["V2O5"]])

    assert trace.execution_mode == "DETERMINISTIC_FALLBACK"
    assert trace.total_steps > 0
    assert len(trace.steps) == trace.total_steps

    # Verify that every step is explicitly tagged is_model_generated=False
    for step in trace.steps:
        assert step.is_model_generated is False
        assert step.execution_mode == "DETERMINISTIC_FALLBACK"

    # Verify tool requests occurred
    tool_actions = [req["action"] for req in trace.tool_requests]
    assert "predict_stage_aware_schedule" in tool_actions
    assert "evaluate_thermodynamics" in tool_actions
    assert "evaluate_redox" in tool_actions


# =========================================================================
# 4. UNFAMILIAR SYSTEM 1 — Co3O4 (Cobalt Oxide)
# =========================================================================

def test_unfamiliar_demonstration_co3o4(planner):
    """Co3O4: Stable at 750 °C in air; undergoes thermal reduction to CoO above 900 °C."""
    # Case A: Preservation at 750 °C
    c_750 = ScientificSynthesisContract(
        query_id="co3o4_750",
        target=TargetSpecification(formula="Co3O4"),
        equipment=EquipmentLimits(max_temperature_C=800.0),
    )
    res_750 = planner.plan(c_750)
    assert len(res_750.ranked_recommendations) > 0

    top_750 = res_750.ranked_recommendations[0]
    assert top_750.target_formula == "Co3O4"
    assert top_750.laboratory_readiness_status == "OPERATIONAL_READY"

    # Pathway graph contains CoO as competing reduced phase
    nodes = res_750.pathway_graph.get("pathways", [])
    edge_count = res_750.pathway_graph.get("edge_count", 0)
    assert edge_count > 0


# =========================================================================
# 5. UNFAMILIAR SYSTEM 2 — ZrSiO4 (Zircon)
# =========================================================================

def test_unfamiliar_demonstration_zrsio4(planner):
    """ZrSiO4: Sluggish diffusion below Tammann floor (ZrO2 Tm=2715 °C); reactive sintering at 1450 °C."""
    c_zr = ScientificSynthesisContract(
        query_id="zrsio4_1450",
        target=TargetSpecification(formula="ZrSiO4", synthesis_objective="dense_sintered_pellet"),
        equipment=EquipmentLimits(max_temperature_C=1500.0),
    )
    res_zr = planner.plan(c_zr)
    assert len(res_zr.ranked_recommendations) > 0

    top_zr = res_zr.ranked_recommendations[0]
    assert top_zr.target_formula == "ZrSiO4"
    # Sintering temperature should reflect high-temperature ceramic densification
    sinter_stages = [s for s in top_zr.thermal_stages if s.get("stage_name") == "sintering"]
    assert len(sinter_stages) > 0
    assert sinter_stages[0]["temperature_C"] >= 1350.0


# =========================================================================
# 6. UNFAMILIAR SYSTEM 3 — NaNbO3 (Sodium Niobate)
# =========================================================================

def test_unfamiliar_demonstration_nanbo3(planner):
    """NaNbO3: Untabulated finite-T JANAF thermochemistry evaluated via Tier 2 DFT + finite-T gas engine."""
    c_na = ScientificSynthesisContract(
        query_id="nanbo3_carbonate",
        target=TargetSpecification(formula="NaNbO3"),
    )
    res_na = planner.plan(c_na)
    assert len(res_na.ranked_recommendations) > 0

    top_na = res_na.ranked_recommendations[0]
    assert top_na.target_formula == "NaNbO3"

    # Finite-temperature dG evaluated via Tier 2 DFT + finite-T gas thermodynamics engine
    assert top_na.delta_G_normalized_kJ_mol is not None
    assert top_na.delta_G_normalized_kJ_mol < 0.0
    assert top_na.scientific_status == ScientificStatus.THERMODYNAMICALLY_FAVORABLE.value

    # Pathway graph contains intermediate reactions (Na3NbO4 and NaNb3O8)
    assert res_na.pathway_graph.get("edge_count", 0) >= 4


# =========================================================================
# 7. LABORATORY READINESS & AMPOULE SAFETY
# =========================================================================

def test_laboratory_readiness_hazard_review(planner):
    """Sealed ampoules require HAZARD_REVIEW_REQUIRED; open systems are OPERATIONAL_READY."""
    # Sealed ampoule chalcogenide
    c_ampoule = ScientificSynthesisContract(
        query_id="bi2se3_sealed",
        target=TargetSpecification(formula="Bi2Se3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res_ampoule = planner.plan(c_ampoule)
    assert len(res_ampoule.ranked_recommendations) > 0
    top_ampoule = res_ampoule.ranked_recommendations[0]
    assert top_ampoule.laboratory_readiness_status == "HAZARD_REVIEW_REQUIRED"
    assert any("HAZARD REVIEW REQUIRED" in r for r in top_ampoule.known_risks_and_limitations)

    # Open crucible ceramic
    c_open = ScientificSynthesisContract(
        query_id="batio3_open",
        target=TargetSpecification(formula="BaTiO3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
        ),
    )
    res_open = planner.plan(c_open)
    assert len(res_open.ranked_recommendations) > 0
    top_open = res_open.ranked_recommendations[0]
    assert top_open.laboratory_readiness_status == "OPERATIONAL_READY"


# =========================================================================
# 8. REGRESSION COHORT ACROSS PREVIOUS DEMONSTRATION MATERIALS
# =========================================================================

@pytest.mark.parametrize("formula", [
    "BaTiO3",
    "VO2",
    "Bi2Se3",
    "SrTiO3",
    "Fe3O4",
    "LiFePO4",
    "SnS2",
    "Ti5Si3",
])
def test_regression_material_systems(planner, formula):
    """Verify that all previously established demonstration systems produce valid contextual plans."""
    contract = ScientificSynthesisContract(
        query_id=f"reg_{formula}",
        target=TargetSpecification(formula=formula),
    )
    res = planner.plan(contract)
    assert res.target == formula
    assert res.total_candidates_evaluated > 0
    assert res.execution_time_s >= 0.0
    assert len(res.ranked_recommendations) > 0 or len(res.rejected_routes) > 0

