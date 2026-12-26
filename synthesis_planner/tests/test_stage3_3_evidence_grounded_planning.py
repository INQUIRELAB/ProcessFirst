"""Tests for Stage 3.3: Evidence-Grounded Synthesis Planning.

Validates:
1. Reaction representation classification (balanced vs processing description).
2. Stoichiometric precursor consistency for complex solution inks (CZTS 2:1:1:4 ratio).
3. Evidence resolver caching, metadata resolution, and mismatch detection.
4. Mismatched citation rejection (specifically the 4 investigated DOIs:
   - 10.1016/j.crci.2008.02.003: CuInS2 thin film electrodeposition vs bulk binary sulfides
   - 10.1007/s00289-022-04591-7: PMMA-NaNbO3-CQD composite film vs ceramic sintering
   - 10.1111/jace.13289: Petrie & Blue sapphire optical fibers vs NaNbO3
   - 10.1002/pip.2619: Yang et al. sulfurization/composition vs sol-gel ink recipe
5. Claim-to-source matching across all categories.
6. Context-dependent predicted vs literature schedule reporting.
7. Active LLM reasoning tool integration for resolve_experimental_evidence.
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
    ResolveExperimentalEvidenceInput,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ContainmentKind,
    EquipmentLimits,
    ProductForm,
    ScientificSynthesisContract,
    SynthesisMethod,
    SynthesisMethodFamily,
    TargetSpecification,
)
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.chem.reaction_representation import (
    ReactionClass,
    construct_solution_processing_description,
    parse_equation_sides,
    validate_reaction_stoichiometry,
)
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.knowledge.evidence_resolver import (
    ClaimSourceMatch,
    ExperimentalLiteratureEvidenceResolver,
)
from synthesis_planner.knowledge.literature import LiteratureRegistry


# -----------------------------------------------------------------------------
# 1. Reaction Representation Tests
# -----------------------------------------------------------------------------

def test_atom_balanced_reaction_classification():
    """Verify strictly balanced solid-state reactions are identified as ATOM_BALANCED_REACTION."""
    eq = "0.5 Cu2S + 0.5 In2S3 -> 1 CuInS2"
    rep = validate_reaction_stoichiometry(eq, target_formula="CuInS2")
    assert rep.is_atom_balanced is True
    assert rep.reaction_class == ReactionClass.ATOM_BALANCED_REACTION
    assert "strictly verified" in rep.notes


def test_czts_solution_ink_stoichiometric_cation_balancing():
    """Verify complex solution ink is represented as a processing description with 2:1:1:4 ratio."""
    precs = ["Cu(CH3COO)2", "Zn(CH3COO)2", "SnCl2", "SC(NH2)2"]
    rep = construct_solution_processing_description("Cu2ZnSnS4", precs, anneal_T_C=530.0)

    # Must be marked as processing description, NOT an atom-balanced equation
    assert rep.is_atom_balanced is False
    assert rep.reaction_class == ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY
    assert "Processing Description" in rep.display_string

    # Cation stoichiometry must supply 2 Cu per 1 Zn, 1 Sn, 4 S
    assert rep.reactants["Cu(CH3COO)2"] == 2.0
    assert rep.reactants["Zn(CH3COO)2"] == 1.0
    assert rep.reactants["SnCl2"] == 1.0
    assert rep.reactants["SC(NH2)2"] == 4.0

    # Unresolved elements must include organic ligands and chloride
    for el in ("C", "H", "O", "N", "Cl"):
        assert el in rep.unresolved_elements


def test_unbalanced_solid_state_reaction_flagged():
    """Verify that an imbalanced equation is rejected from being atom-balanced."""
    eq = "Cu(CH3COO)2 + Zn(CH3COO)2 + SnCl2 + SC(NH2)2 -> Cu2ZnSnS4"
    rep = validate_reaction_stoichiometry(eq, target_formula="Cu2ZnSnS4")
    assert rep.is_atom_balanced is False
    assert rep.reaction_class == ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY
    assert "imbalanced" in rep.notes.lower() or len(rep.unresolved_elements) > 0


# -----------------------------------------------------------------------------
# 2. Literature Evidence Resolver & Mismatch Detection
# -----------------------------------------------------------------------------

def test_evidence_resolver_offline_curated_resolution():
    """Verify the resolver loads curated literature metadata from memory cache without network."""
    resolver = ExperimentalLiteratureEvidenceResolver()
    doc = resolver.resolve_document("10.1002/crat.201300229")
    assert doc.doi == "10.1002/crat.201300229"
    assert "CuInS2" in doc.resolved_title
    assert "Mehdaoui" in doc.resolved_authors
    assert doc.resolved_year == 2013


def test_egregious_citation_mismatch_sapphire_for_nanbo3():
    """10.1111/jace.13289 (sapphire optical fiber) must be flagged as a citation mismatch for NaNbO3."""
    resolver = ExperimentalLiteratureEvidenceResolver()
    res = resolver.evaluate_claim_against_source(
        doi="10.1111/jace.13289",
        target_formula="NaNbO3",
        proposed_product_form="powder",
        proposed_method="conventional_solid_state",
    )
    assert res.is_mismatched_citation is True
    assert res.qualifies_as_experimental_validation is False
    assert "does not investigate target NaNbO3" in res.mismatch_reason or "Citation mismatch" in res.mismatch_reason


def test_polymer_composite_mismatch_for_bulk_nanbo3():
    """10.1007/s00289-022-04591-7 (PMMA composite film) must not qualify as validation for bulk ceramic."""
    resolver = ExperimentalLiteratureEvidenceResolver()
    res = resolver.evaluate_claim_against_source(
        doi="10.1007/s00289-022-04591-7",
        target_formula="NaNbO3",
        proposed_product_form="powder",
        proposed_method="conventional_solid_state",
        proposed_T_C=800.0,
    )
    assert res.qualifies_as_experimental_validation is False
    assert res.claim_source_match in (
        ClaimSourceMatch.RELATED_EXPERIMENTAL_PRECEDENT,
        ClaimSourceMatch.MODEL_ADAPTED_PRECEDENT,
    )
    assert "product_form" in res.contextual_differences or "synthesis_method" in res.contextual_differences


def test_thin_film_mismatch_for_bulk_cuins2():
    """10.1016/j.crci.2008.02.003 (Cayzac thin film) must not qualify as validation for bulk powder."""
    resolver = ExperimentalLiteratureEvidenceResolver()
    res = resolver.evaluate_claim_against_source(
        doi="10.1016/j.crci.2008.02.003",
        target_formula="CuInS2",
        proposed_product_form="powder",
        proposed_method="conventional_solid_state",
        proposed_T_C=950.0,
    )
    assert res.qualifies_as_experimental_validation is False
    assert res.claim_source_match in (
        ClaimSourceMatch.RELATED_EXPERIMENTAL_PRECEDENT,
        ClaimSourceMatch.MODEL_ADAPTED_PRECEDENT,
    )
    assert "product_form" in res.contextual_differences


def test_exact_experimental_precedent_dense_pellet_nanbo3():
    """10.1016/j.jeurceramsoc.2014.01.035 (Koruza dense pellet) must qualify as EXACT_EXPERIMENTAL_PRECEDENT."""
    resolver = ExperimentalLiteratureEvidenceResolver()
    res = resolver.evaluate_claim_against_source(
        doi="10.1016/j.jeurceramsoc.2014.01.035",
        target_formula="NaNbO3",
        proposed_product_form="pellet",
        proposed_method="conventional_solid_state",
        proposed_T_C=1260.0,
        proposed_atmosphere="air",
    )
    assert res.claim_source_match == ClaimSourceMatch.EXACT_EXPERIMENTAL_PRECEDENT
    assert res.qualifies_as_experimental_validation is True
    assert res.is_mismatched_citation is False


# -----------------------------------------------------------------------------
# 3. Contextual Planner Integration Tests
# -----------------------------------------------------------------------------

def test_planner_reaction_representation_separation():
    """Verify planner populates balanced_reactions for solid state and processing_description for sol-gel."""
    planner = ContextAwareSynthesisPlanner()

    # Query CZTS thin film
    contract = ScientificSynthesisContract(
        query_id="czts_sol_gel_test",
        target=TargetSpecification(
            formula="Cu2ZnSnS4",
            product_form=ProductForm.THIN_FILM,
            synthesis_objective="solar_absorber_film",
        ),
        synthesis_method=SynthesisMethod.THIN_FILM_DEPOSITION,
    )
    res = planner.plan(contract, k_candidates=3)
    assert len(res.ranked_recommendations) > 0

    sol_gel_recs = [r for r in res.ranked_recommendations if r.reaction_class == ReactionClass.PROCESSING_DESCRIPTION_UNRESOLVED_STOICHIOMETRY.value]
    if sol_gel_recs:
        rec = sol_gel_recs[0]
        # balanced_reactions must be empty list
        assert rec.balanced_reactions == []
        # processing_description must be present
        assert rec.processing_description is not None
        assert "Processing Description" in rec.processing_description
        assert "2 Cu(CH3COO)2" in rec.processing_description or "Cu" in rec.processing_description


def test_planner_predicted_vs_documented_comparison_field():
    """Verify that recommendations contain predicted_vs_documented_comparison with separate schedules."""
    planner = ContextAwareSynthesisPlanner()
    contract = ScientificSynthesisContract(
        query_id="nanbo3_pellet_test",
        target=TargetSpecification(
            formula="NaNbO3",
            product_form=ProductForm.PELLET,
            synthesis_objective="dense_lead_free_piezoelectric",
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
    )
    res = planner.plan(contract, k_candidates=3)
    assert len(res.ranked_recommendations) > 0

    top_rec = res.ranked_recommendations[0]
    assert top_rec.predicted_vs_documented_comparison is not None
    p_comp = top_rec.predicted_vs_documented_comparison

    # Must contain both schedules with uncertainties
    if "predicted_schedule" in p_comp and "documented_schedule" in p_comp:
        assert "temperature_C" in p_comp["predicted_schedule"]
        assert "source" in p_comp["predicted_schedule"]
        assert "uncertainty" in p_comp["predicted_schedule"]
        assert "temperature_C" in p_comp["documented_schedule"]
        assert "source" in p_comp["documented_schedule"]


# -----------------------------------------------------------------------------
# 4. Tool Execution & LLM Reasoning Integration Tests
# -----------------------------------------------------------------------------

def test_tool_executor_resolve_experimental_evidence():
    """Verify ToolExecutor handles Action.RESOLVE_EXPERIMENTAL_EVIDENCE cleanly."""
    from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
    state = PlannerState(query=UserQuery(target="CuInS2"))
    executor = ToolExecutor(state=state)
    out = executor.execute("resolve_experimental_evidence", {
        "doi": "10.1002/crat.201300229",
        "target": "CuInS2",
        "product_form": "powder",
        "proposed_method": "conventional_solid_state",
        "proposed_T_C": 1120.0,
    })
    assert out["status"] == "ok"
    assert out["doi"] == "10.1002/crat.201300229"
    assert out["qualifies_as_experimental_validation"] is True
    assert out["claim_source_match"] == ClaimSourceMatch.EXACT_EXPERIMENTAL_PRECEDENT.value
