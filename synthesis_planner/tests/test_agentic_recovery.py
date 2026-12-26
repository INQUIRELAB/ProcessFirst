"""Unit tests for Pillar 3: Agentic Chemical Route Recovery, Safety Envelopes, and Literature Precedents."""

import pytest
from synthesis_planner.chem.mutations import (
    mutate_precursors,
    recommend_atmosphere_redox,
    recommend_eutectic_flux,
)
from synthesis_planner.chem.safety import check_precursor_safety
from synthesis_planner.models.retrieval.precedent_retrieval import (
    LiteraturePrecedentRetriever,
    default_precedent_retriever,
)
from synthesis_planner.agents.planner.recovery import (
    CandidateRecoveryManager,
    prescreen_route,
)
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor


def test_safety_envelope_blocks_pyrophoric_metal_powders():
    """Verify that pure metallic rare-earth and alkali metal powders are blocked in high-T oxide syntheses."""
    # Metallic Er in air at 800 °C for oxide synthesis
    safe, reason = check_precursor_safety(["Er", "Fe2O3", "MnO2"], target="ErMnFeO4", atmosphere_kind="air", T_C=800.0)
    assert not safe
    assert "pyrophoric" in reason.lower()
    assert "Er" in reason

    # Metallic La in air
    safe, reason = check_precursor_safety(["La", "Al2O3"], target="LaAlO3", atmosphere_kind="air", T_C=1000.0)
    assert not safe
    assert "pyrophoric" in reason.lower()

    # Stable oxides pass safety envelope cleanly
    safe, reason = check_precursor_safety(["Er2O3", "Fe2O3", "MnCO3"], target="ErMnFeO4", atmosphere_kind="air", T_C=1000.0)
    assert safe
    assert reason == "safety_envelope_passed"


def test_safety_envelope_blocks_explosive_azides():
    """Verify that azide reagents are rejected at elevated temperatures."""
    safe, reason = check_precursor_safety(["NaN3", "Fe2O3"], target="NaFeO2", T_C=400.0)
    assert not safe
    assert "detonation" in reason.lower()


def test_precedent_retrieval_exact_and_analogue():
    """Verify that the literature precedent retriever extracts verified peer-reviewed routes from records.parquet."""
    retriever = default_precedent_retriever()
    
    # Exact match for ErMnFeO4
    recipes = retriever.retrieve_precedents("ErMnFeO4", limit=5)
    assert len(recipes) >= 1
    exact = recipes[0]
    assert exact.match_type == "exact"
    assert "Er2O3" in exact.precursors
    assert "Fe2O3" in exact.precursors
    assert "MnCO3" in exact.precursors
    assert exact.doi == "10.1016/j.jmmm.2021.168878"
    assert exact.max_heating_T_C == 1000.0


def test_chemical_mutation_operators():
    """Verify counterion exchange and refractory oxide substitutions."""
    # Metal to oxide mutation
    mutations = mutate_precursors(["Er", "Fe2O3", "MnO2"], target="ErMnFeO4")
    assert len(mutations) >= 1
    mut_precs, applied = mutations[0]
    assert "Er2O3" in mut_precs
    assert "Er" not in mut_precs
    assert applied[0].exchange_type == "metal_to_compound"

    # Refractory oxide to decomposing carbonate mutation
    mutations_cao = mutate_precursors(["CaO", "TiO2"], target="CaTiO3")
    assert len(mutations_cao) >= 1
    found_carbonate = any("CaCO3" in c[0] for c in mutations_cao)
    assert found_carbonate


def test_molten_salt_flux_recommendation():
    """Verify that eutectic molten salt flux is recommended when refractory bottlenecks exist."""
    # Al2O3 + MgO (spinel) has refractory MgO bottleneck (Tm = 2852 °C)
    flux_rec = recommend_eutectic_flux(["Al2O3", "MgO"], dwell_T_C=900.0, kinetic_verdict="fail")
    assert flux_rec is not None
    assert "NaCl-KCl" in flux_rec.flux_system
    assert flux_rec.eutectic_T_C == 658.0
    assert flux_rec.refractory_bottleneck == "MgO"

    # Low temperature window (500 °C)
    flux_rec_low = recommend_eutectic_flux(["ZrO2", "Y2O3"], dwell_T_C=500.0, kinetic_verdict="fail")
    assert flux_rec_low is not None
    assert "LiCl-KCl" in flux_rec_low.flux_system
    assert flux_rec_low.eutectic_T_C == 352.0


def test_candidate_recovery_manager_end_to_end():
    """Verify that CandidateRecoveryManager catches pyrophoric proposal and recovers via literature precedent."""
    q = UserQuery(target="ErMnFeO4", sample_mass_g=1.0)
    state = PlannerState(query=q)
    executor = ToolExecutor(state)
    manager = CandidateRecoveryManager(executor)

    # 1. Propose unsafe metallic Er route
    route_bad, _ = executor.create_route(["Er", "Fe2O3", "MnCO3"], origin="bad_proposal")
    assert route_bad is not None

    # Prescreen must fail due to pyrophoric metallic Er
    ok, reason = prescreen_route(route_bad, executor)
    assert not ok
    assert "pyrophoric" in reason.lower()
    state.hard_blocked_routes[route_bad.route_id] = [reason]

    # 2. Trigger systematic agentic recovery
    rec_obs = manager.recover(failing_route_id=route_bad.route_id)
    assert rec_obs is not None
    assert rec_obs.get("status") in ("ok", "terminal")
    assert state.terminal is not None

    # Verify recovery history recorded literature precedent provenance
    assert len(state.recovery_history) >= 1
    rec_record = state.recovery_history[-1]
    assert rec_record["recovery_mode"] == "literature_precedent"
    assert rec_record["doi"] == "10.1016/j.jmmm.2021.168878"
    assert sorted(rec_record["precursors"]) == ["Er2O3", "Fe2O3", "MnCO3"]

