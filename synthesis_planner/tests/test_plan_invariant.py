"""Mutation-based negative tests and chemistry invariant regression suite.

Verifies:
1. Omitting a minor dopant element is caught (PHYSICAL_CONFLICT).
2. Omitting an essential bulk element is caught (PHYSICAL_CONFLICT).
3. Requiring an unsupplied environmental reactant (e.g., oxygen uptake under vacuum/inert) is caught.
4. Omitting a necessary chalcogen or halogen source is caught (PHYSICAL_CONFLICT).
5. The specific mutated ub020 precursor set (omitting Na) fails unconditionally with PHYSICAL_CONFLICT.
6. Failure cannot be bypassed by uncertainty overrides or fallback behaviors.
7. Valid routes pass cleanly with valid=True and PASS status.
8. Route correspondence mismatches are flagged when final precursors diverge from guard-approved routes.
"""

import pytest
from synthesis_planner.chem.plan_invariant import (
    PlanInvariantResult,
    verify_final_plan_chemistry,
)
from synthesis_planner.models.conditions.stage_aware import (
    ScheduleDecisionStatus,
    StageAwareTemperatureExpert,
)


@pytest.fixture(scope="module")
def expert():
    return StageAwareTemperatureExpert()


def test_omitting_minor_dopant_fails(expert):
    """Confirm that omitting a 5% minor dopant (Gd) fails with PHYSICAL_CONFLICT."""
    target = "Ba0.5Gd0.05Ti0.5Fe0.5Bi0.45O3"
    # Ground truth / valid precursors: BaCO3, Gd2O3, TiO2, Fe2O3, Bi2O3
    mutated_precursors = ("BaCO3", "TiO2", "Fe2O3", "Bi2O3")  # Missing Gd2O3

    inv = verify_final_plan_chemistry(target, mutated_precursors, atmosphere="air")
    assert not inv.valid
    assert inv.status == "VIOLATION"
    assert "Gd" in inv.missing_elements
    assert any("Elemental inventory violation" in d for d in inv.violation_details)

    # Verify that predict_schedule enforces PHYSICAL_CONFLICT
    sched = expert.predict_schedule(target, mutated_precursors, objective="pellet_sintering")
    assert sched.decision_status == ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert not sched.plan_chemistry_valid
    assert any("Elemental inventory violation" in c for c in sched.decision_conflicts)


def test_omitting_bulk_element_fails(expert):
    """Confirm that omitting a stoichiometric bulk element (Ba) fails with PHYSICAL_CONFLICT."""
    target = "BaTiO3"
    mutated_precursors = ("TiO2",)  # Missing Ba

    inv = verify_final_plan_chemistry(target, mutated_precursors, atmosphere="air")
    assert not inv.valid
    assert inv.status == "VIOLATION"
    assert "Ba" in inv.missing_elements

    sched = expert.predict_schedule(target, mutated_precursors, objective="pellet_sintering")
    assert sched.decision_status == ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert not sched.plan_chemistry_valid
    assert any("Elemental inventory violation" in c for c in sched.decision_conflicts)


def test_unsupplied_environmental_reactant_fails(expert):
    """Confirm that requiring oxygen uptake under vacuum/inert atmosphere fails with PHYSICAL_CONFLICT."""
    target = "LiCoO2"
    precursors = ("Li2CO3", "Co")  # Needs 0.5 O2 to oxidize metallic Co to LiCoO2

    # Under air, oxygen uptake is permitted
    inv_air = verify_final_plan_chemistry(target, precursors, atmosphere="air", containment="open_flow")
    assert inv_air.valid
    assert inv_air.balanced_reaction_str is not None

    # Under vacuum or inert, oxygen uptake is physically impossible
    inv_vac = verify_final_plan_chemistry(target, precursors, atmosphere="vacuum", containment="sealed_ampoule")
    assert not inv_vac.valid
    assert inv_vac.status == "VIOLATION"

    sched_vac = expert.predict_schedule(
        target,
        precursors,
        objective="sealed_ampoule_synthesis",
        constraints={"atmosphere": "vacuum", "containment": "sealed_ampoule"},
    )
    assert sched_vac.decision_status == ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert not sched_vac.plan_chemistry_valid


def test_omitting_chalcogen_or_halogen_fails(expert):
    """Confirm that omitting a necessary chalcogen (Se) fails with PHYSICAL_CONFLICT."""
    target = "In0.04Bi1.96Te0.3Se2.7"
    mutated_precursors = ("Bi", "In", "Te")  # Missing Se

    inv = verify_final_plan_chemistry(target, mutated_precursors, atmosphere="argon_inert")
    assert not inv.valid
    assert inv.status == "VIOLATION"
    assert "Se" in inv.missing_elements

    sched = expert.predict_schedule(target, mutated_precursors, objective="sealed_ampoule_synthesis")
    assert sched.decision_status == ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert not sched.plan_chemistry_valid
    assert any("Elemental inventory violation" in c for c in sched.decision_conflicts)


def test_mutated_ub020_omitting_sodium_fails_unconditionally(expert):
    """Confirm that the mutated ub020 precursor set (omitting Na) fails unconditionally."""
    target = "Na0.03Te0.65Pb0.97Se0.1S0.25"
    mutated_precursors = ("Pb", "PbS", "Se", "Te")  # Missing Na

    inv = verify_final_plan_chemistry(target, mutated_precursors, atmosphere="argon_inert")
    assert not inv.valid
    assert inv.status == "VIOLATION"
    assert "Na" in inv.missing_elements

    sched = expert.predict_schedule(target, mutated_precursors, objective="sealed_ampoule_synthesis")
    # Must fail unconditionally as PHYSICAL_CONFLICT regardless of other uncertainty flags
    assert sched.decision_status == ScheduleDecisionStatus.PHYSICAL_CONFLICT.value
    assert not sched.plan_chemistry_valid
    assert any("Elemental inventory violation" in c for c in sched.decision_conflicts)
    assert "REJECTED" in sched.decision_summary


def test_valid_ub020_passes(expert):
    """Confirm that the genuine literature and model routes for ub020 conserve all elements and pass."""
    target = "Na0.03Te0.65Pb0.97Se0.1S0.25"
    # Literature route
    lit_precursors = ("Na", "Pb", "PbS", "Se", "Te")
    inv_lit = verify_final_plan_chemistry(target, lit_precursors, atmosphere="argon_inert", containment="sealed_ampoule")
    assert inv_lit.valid
    assert inv_lit.status == "PASS"
    assert len(inv_lit.missing_elements) == 0
    assert inv_lit.balanced_reaction_str is not None

    # Model predicted route
    model_precursors = ("Na", "Pb", "S", "Se", "Te")
    inv_model = verify_final_plan_chemistry(target, model_precursors, atmosphere="argon_inert", containment="sealed_ampoule")
    assert inv_model.valid
    assert inv_model.status == "PASS"
    assert len(inv_model.missing_elements) == 0
    assert inv_model.balanced_reaction_str is not None


def test_route_correspondence_check():
    """Verify that divergence between final proposal and guard-approved route is caught."""
    target = "Na0.03Te0.65Pb0.97Se0.1S0.25"
    final_precursors = ("Pb", "PbS", "Se", "Te")
    approved_precursors = ("Na", "Pb", "PbS", "Se", "Te")

    inv = verify_final_plan_chemistry(
        target,
        final_precursors,
        approved_precursors=approved_precursors,
    )
    assert not inv.valid
    assert len(inv.route_correspondence_errors) > 0
    assert any("Route correspondence mismatch" in err for err in inv.route_correspondence_errors)

