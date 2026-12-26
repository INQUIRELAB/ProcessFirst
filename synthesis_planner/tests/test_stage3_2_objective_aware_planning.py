"""Integration Tests for Stage 3.2: Objective-Aware, Multi-Route Scientific Planning.

Verifies:
1. Product-form influence on method selection (bulk powder vs thin film vs dense pellet).
2. Prohibits silent chemical inference of product form from formula alone.
3. Separation of recommendation dimensions (scientific, evidence, constraint, safety).
4. Multi-method candidate generation and competing reaction networks.
5. Non-fabrication of missing finite-temperature thermochemical data.
6. Hard constraint enforcement (equipment limit, atmosphere, user inventory).
7. Literature citation resolution with DOI and product form.
"""

from __future__ import annotations

import pytest

from synthesis_planner.agents.planner.context_planner import (
    ConstraintStatus,
    ContextAwareSynthesisPlanner,
    EvidenceStatus,
    ExperimentalSafetyStatus,
    ScientificDecisionOutcome,
    ScientificStatus,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EquipmentLimits,
    EnvironmentSpecification,
    PrecursorInput,
    ProductForm,
    ProvenanceSource,
    ScientificSynthesisContract,
    SynthesisMethod,
    SynthesisMethodFamily,
    TargetSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.knowledge.literature import LiteratureRegistry


@pytest.fixture(scope="module")
def planner() -> ContextAwareSynthesisPlanner:
    return ContextAwareSynthesisPlanner(resources=Resources(), llm=None)


def test_product_form_not_inferred_silently(planner: ContextAwareSynthesisPlanner):
    """Planner must NOT infer bulk powder silently from formula alone without qualification."""
    contract = ScientificSynthesisContract(
        query_id="test_unspecified_product_form",
        target=TargetSpecification(formula="CuInS2", product_form=ProductForm.UNSPECIFIED),
    )
    assert not contract.is_product_form_specified()
    pform, qual_msg = contract.get_effective_product_form()
    assert "ASSUMPTION" in qual_msg
    assert "clarif" in qual_msg.lower() or "unspecified" in qual_msg.lower()


def test_product_form_influences_method_selection_cuins2(planner: ContextAwareSynthesisPlanner):
    """Requesting THIN_FILM for CuInS2 prioritizes deposition/sol-gel routes over sealed bulk ampoules."""
    # Run A: Thin film objective
    contract_film = ScientificSynthesisContract(
        query_id="test_cuins2_film",
        target=TargetSpecification(
            formula="CuInS2",
            product_form=ProductForm.THIN_FILM,
            synthesis_objective="thin_film_absorber",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.THIN_FILM_DEPOSITION,
        equipment=EquipmentLimits(max_temperature_C=600.0),
    )
    res_film = planner.plan(contract_film)
    assert len(res_film.ranked_recommendations) > 0
    top_film = res_film.ranked_recommendations[0]

    # Verify top route is compatible with thin-film deposition (e.g. sol-gel / spray)
    assert top_film.scientific_status != ScientificStatus.METHOD_INCOMPATIBLE.value
    assert top_film.product_form == ProductForm.THIN_FILM.value or "film" in top_film.synthesis_method_family

    # Run B: Bulk powder objective
    contract_bulk = ScientificSynthesisContract(
        query_id="test_cuins2_bulk",
        target=TargetSpecification(
            formula="CuInS2",
            product_form=ProductForm.POWDER,
            synthesis_objective="bulk_polycrystalline",
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        synthesis_method=SynthesisMethod.SOLID_STATE_CERAMIC,
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
        equipment=EquipmentLimits(max_temperature_C=1100.0),
    )
    res_bulk = planner.plan(contract_bulk)
    assert len(res_bulk.ranked_recommendations) > 0
    top_bulk = res_bulk.ranked_recommendations[0]

    # Bulk route should use sealed ampoule for chalcogenide powder
    assert top_bulk.containment == ContainmentKind.SEALED_AMPOULE.value
    assert top_bulk.experimental_safety_status == ExperimentalSafetyStatus.SAFETY_REVIEW_MANDATED_SEALED_VESSEL.value


def test_pellet_vs_powder_processing_stages_nanbo3(planner: ContextAwareSynthesisPlanner):
    """Dense ceramic pellet requires multi-stage calcination and high-T sintering; powder reaction stops earlier."""
    # A. Powder
    c_powder = ScientificSynthesisContract(
        query_id="test_nanbo3_powder",
        target=TargetSpecification(
            formula="NaNbO3",
            product_form=ProductForm.POWDER,
            synthesis_objective="catalyst_powder",
        ),
    )
    res_powder = planner.plan(c_powder)
    top_p = res_powder.ranked_recommendations[0]
    p_stages = [s["stage_name"] for s in top_p.thermal_stages]
    # Powder stops at calcination/synthesis reaction without sintering dwell
    assert any("calcination" in s or "synthesis" in s for s in p_stages)
    assert top_p.thermal_stages[-2]["temperature_C"] <= 950.0  # Held below sintering floor to prevent Na volatilization

    # B. Dense pellet
    c_pellet = ScientificSynthesisContract(
        query_id="test_nanbo3_pellet",
        target=TargetSpecification(
            formula="NaNbO3",
            product_form=ProductForm.DENSE_PELLET,
            synthesis_objective="dense_piezoelectric_pellet",
        ),
    )
    res_pellet = planner.plan(c_pellet)
    top_pellet = res_pellet.ranked_recommendations[0]
    pellet_stages = [s["stage_name"] for s in top_pellet.thermal_stages]
    assert any("calcination" in s for s in pellet_stages)
    assert any("sintering" in s for s in pellet_stages)
    assert top_pellet.thermal_stages[-2]["temperature_C"] >= 1200.0  # Sintering floor for pellet densification


def test_four_separated_recommendation_dimensions(planner: ContextAwareSynthesisPlanner):
    """Verify that RankedSynthesisRecommendation provides 4 independent recommendation dimensions."""
    contract = ScientificSynthesisContract(
        query_id="test_dimensions",
        target=TargetSpecification(
            formula="CuInS2",
            product_form=ProductForm.POWDER,
            provenance=ProvenanceSource.USER_SPECIFIED,
        ),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res = planner.plan(contract)
    rec = res.ranked_recommendations[0]

    # Verify all 4 attributes are present and typed
    assert hasattr(rec, "scientific_status")
    assert hasattr(rec, "evidence_status")
    assert hasattr(rec, "constraint_status")
    assert hasattr(rec, "experimental_safety_status")

    assert rec.scientific_status in [s.value for s in ScientificStatus]
    assert rec.evidence_status in [e.value for e in EvidenceStatus]
    assert rec.constraint_status in [c.value for c in ConstraintStatus]
    assert rec.experimental_safety_status in [s.value for s in ExperimentalSafetyStatus]

    # In a sealed ampoule with S, safety review is mandated while constraints are satisfied
    assert rec.experimental_safety_status == ExperimentalSafetyStatus.SAFETY_REVIEW_MANDATED_SEALED_VESSEL.value
    assert rec.constraint_status == ConstraintStatus.ALL_CONSTRAINTS_SATISFIED.value


def test_missing_finite_temperature_thermo_not_fabricated(planner: ContextAwareSynthesisPlanner):
    """When target species is untabulated in finite-T JANAF/CEA, Tier 2 DFT + finite-T gas engine computes real Delta_rG."""
    contract = ScientificSynthesisContract(
        query_id="test_missing_thermo",
        target=TargetSpecification(formula="BaTiO3", provenance=ProvenanceSource.USER_SPECIFIED),
    )
    res = planner.plan(contract)
    rec = res.ranked_recommendations[0]

    assert rec.delta_G_normalized_kJ_mol is not None
    assert rec.delta_G_normalized_kJ_mol < 0.0
    assert rec.scientific_status == ScientificStatus.THERMODYNAMICALLY_FAVORABLE.value
    assert rec.evidence_status in (EvidenceStatus.UNRESOLVED_DATA.value, EvidenceStatus.LITERATURE_SUPPORTED_CONDITIONS.value, EvidenceStatus.EXPERIMENTALLY_VALIDATED.value, EvidenceStatus.CALCULATED_SUPPORT_ONLY.value)


def test_hard_constraint_enforcement_equipment_limit(planner: ContextAwareSynthesisPlanner):
    """If candidate reaction requires temperature exceeding user equipment HARD_CONSTRAINT, report clearly."""
    contract = ScientificSynthesisContract(
        query_id="test_equip_limit",
        target=TargetSpecification(formula="ZrSiO4", provenance=ProvenanceSource.USER_SPECIFIED),
        equipment=EquipmentLimits(
            max_temperature_C=1100.0,  # ZrSiO4 reactive sintering requires >= 1400 °C
            constraint_type=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res = planner.plan(contract)
    # The route should be rejected or marked as constraint violation
    if res.ranked_recommendations:
        rec = res.ranked_recommendations[0]
        assert rec.constraint_status in (ConstraintStatus.EQUIPMENT_LIMIT_EXCEEDED.value, ConstraintStatus.HARD_CONSTRAINT_VIOLATED.value)
    else:
        assert len(res.rejected_routes) > 0
        assert any("exceeds" in r["rejection_reason"].lower() or "furnace" in r["rejection_reason"].lower() for r in res.rejected_routes)


def test_literature_registry_citations():
    """Verified literature registry returns resolvable citations with exact DOI and product form."""
    reg = LiteratureRegistry()
    precs = reg.find_precedents("CuInS2")
    assert len(precs) >= 2

    # Distinguish film from bulk powder
    films = [p for p in precs if p.product_form == "thin_film"]
    bulks = [p for p in precs if p.product_form == "powder"]
    assert len(films) >= 1
    assert len(bulks) >= 1

    film = films[0]
    assert "10." in film.doi
    assert film.synthesis_method == "thin_film_deposition"
    assert "CuCl2" in film.precursors or "Cu" in film.precursors
