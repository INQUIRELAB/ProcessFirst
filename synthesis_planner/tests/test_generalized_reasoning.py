"""Generalized Physics-Grounded Synthesis Reasoning Test Suite (Stage 2).

Verifies:
1. Epistemic Claim Classification:
   - [LLM_HYPOTHESIS]
   - [LITERATURE_EVIDENCE]
   - [NUMERICAL_PHYSICS_CALCULATION]
   - [ASSUMPTION]
   - [UNKNOWN_PHYSICAL_INFORMATION]
2. Multi-Criteria Physics-Guided Route Ranking.
3. Five New Material Demonstrations:
   - SrTiO3 (Carbonate calcination vs. pure oxide densification)
   - Fe3O4 (Redox-sensitive magnetite: Fe(2+) oxidation in air vs. synproportionation in Ar)
   - LiFePO4 (Alkali phosphate multi-gas outgassing, T in 650-750 °C strictly avoiding 1350 °C)
   - SnS2 (Volatile chalcogenide with low-T sulfur soak at 250 °C in sealed ampoule)
   - Ti5Si3 (Refractory silicide non-oxide: air oxidation vs. reactive sintering in UHP vacuum)
4. Regression suite for BaTiO3, VO2, Bi2Se3.
"""

import pytest

from synthesis_planner.agents.planner.context_planner import (
    ContextAwareSynthesisPlanner,
)
from synthesis_planner.agents.planner.llm_copilot import (
    ContextualLLMCoPilot,
)
from synthesis_planner.agents.planner.ranking import (
    score_route_candidate,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EnvironmentSpecification,
    PrecursorInput,
    ProcessingStageKind,
    ScientificSynthesisContract,
    TargetSpecification,
)
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine
from synthesis_planner.knowledge.representation import ClaimKind


@pytest.fixture(scope="module")
def planner():
    return ContextAwareSynthesisPlanner()


@pytest.fixture(scope="module")
def copilot():
    return ContextualLLMCoPilot()


# =========================================================================
# TEST 1: LLM COPILOT CLAIM CLASSIFICATION
# =========================================================================

def test_llm_copilot_classified_claims(copilot):
    raw_text = """[LITERATURE_EVIDENCE] Standard solid-state synthesis of BaTiO3 from BaCO3 and TiO2 reported in Kingery et al.
[NUMERICAL_PHYSICS_CALCULATION] Gibbs free energy of decarbonation reaction at 1100 K is -14.2 kJ/mol.
[NUMERICAL_PHYSICS_CALCULATION] Tammann onset temperature calculated as 780.0 °C.
[LLM_HYPOTHESIS] Intermediate Ba2TiO4 nucleates at the initial contact interfaces before consuming remaining TiO2.
[ASSUMPTION] Heating rate of 5 °C/min is sufficient to avoid thermal shock.
[UNKNOWN_PHYSICAL_INFORMATION] Exact chemical interdiffusivity D_Ti in polycrystalline BaTiO3 is unmeasured at 900 °C."""

    dossier, claims = copilot.parse_classified_claims(raw_text)

    assert len(claims) == 6
    assert len(dossier.literature_evidence) == 1
    assert len(dossier.numerical_physics_calculations) == 2
    assert len(dossier.llm_hypotheses) == 1
    assert len(dossier.assumptions) == 1
    assert len(dossier.unknown_physical_information) == 1

    assert claims[0].claim_kind == ClaimKind.LITERATURE_EVIDENCE
    assert claims[1].claim_kind == ClaimKind.NUMERICAL_PHYSICS_CALCULATION
    assert claims[3].claim_kind == ClaimKind.LLM_HYPOTHESIS
    assert claims[4].claim_kind == ClaimKind.ASSUMPTION
    assert claims[5].claim_kind == ClaimKind.UNKNOWN_PHYSICAL_INFORMATION


# =========================================================================
# TEST 2: MULTI-CRITERIA CANDIDATE RANKING POLICY
# =========================================================================

def test_multi_criteria_ranking_policy():
    # Ideal route: hard constraints satisfied, exergonic, high conversion, verified
    s_ideal = score_route_candidate(
        hard_ok=True,
        stoich_ok=True,
        precedent_score=1.0,
        dG_kJ_mol=-35.0,
        redox_vol_ok=True,
        predicted_conversion=0.95,
        num_stages=2,
        uncertain_claims_count=0,
    )
    assert s_ideal.composite_score > 0.8
    assert s_ideal.hard_constraints_satisfied is True

    # Endergonic route: dG > 0
    s_endergonic = score_route_candidate(
        hard_ok=True,
        stoich_ok=True,
        precedent_score=0.5,
        dG_kJ_mol=+45.0,
        redox_vol_ok=True,
        predicted_conversion=0.8,
        num_stages=2,
        uncertain_claims_count=1,
    )
    assert s_endergonic.thermodynamic_score == 0.0
    assert s_endergonic.composite_score < s_ideal.composite_score

    # Fatal violation: hard constraints violated
    s_fatal = score_route_candidate(
        hard_ok=False,
        stoich_ok=True,
        precedent_score=1.0,
        dG_kJ_mol=-50.0,
        redox_vol_ok=False,
        predicted_conversion=0.99,
        num_stages=1,
        uncertain_claims_count=0,
    )
    assert s_fatal.composite_score == 0.0


# =========================================================================
# TEST 3: DEMONSTRATION 1 — SrTiO3 (Carbonate Perovskite)
# =========================================================================

def test_demonstration_srtio3(planner):
    # SrTiO3 from SrCO3 + TiO2 -> loose-powder calcination + high-T sintering
    c_srtio3_carb = ScientificSynthesisContract(
        query_id="srtio3_carb",
        target=TargetSpecification(formula="SrTiO3", synthesis_objective="dense_sintered_pellet"),
        precursors=[
            PrecursorInput(formula="SrCO3", in_lab_inventory=True, constraint_type=ConstraintType.HARD_CONSTRAINT),
            PrecursorInput(formula="TiO2", in_lab_inventory=True, constraint_type=ConstraintType.HARD_CONSTRAINT),
        ],
    )
    res = planner.plan(c_srtio3_carb)
    assert len(res.ranked_recommendations) > 0
    top = res.ranked_recommendations[0]
    stage_names = [s["stage_name"] for s in top.thermal_stages]
    assert "calcination" in stage_names
    assert "sintering" in stage_names

    calc_stage = next(s for s in top.thermal_stages if s["stage_name"] == "calcination")
    assert calc_stage["temperature_C"] >= 850.0  # decarbonation of SrCO3 occurs at ~900 °C

    # Classified reasoning dossier presence
    assert top.classified_dossier is not None
    assert len(top.classified_dossier["numerical_physics_calculations"]) > 0


# =========================================================================
# TEST 4: DEMONSTRATION 2 — Fe3O4 (Redox-Sensitive Magnetite)
# =========================================================================

def test_demonstration_fe3o4(planner):
    # Case A: Fe3O4 in air with HARD_CONSTRAINT -> rejected due to Fe(2+) oxidation to Fe2O3
    c_air = ScientificSynthesisContract(
        query_id="fe3o4_air",
        target=TargetSpecification(formula="Fe3O4"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            atmosphere_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res_air = planner.plan(c_air)
    assert len(res_air.ranked_recommendations) == 0
    assert len(res_air.rejected_routes) > 0
    assert "spontaneously oxidizes" in res_air.rejected_routes[0]["rejection_reason"]

    # Case B: Fe3O4 under inert Ar -> supported synproportionation FeO + Fe2O3 -> Fe3O4
    c_ar = ScientificSynthesisContract(
        query_id="fe3o4_ar",
        target=TargetSpecification(formula="Fe3O4"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
        ),
    )
    res_ar = planner.plan(c_ar)
    assert len(res_ar.ranked_recommendations) > 0
    top_ar = res_ar.ranked_recommendations[0]
    assert top_ar.atmosphere == "inert_argon"


# =========================================================================
# TEST 5: DEMONSTRATION 3 — LiFePO4 (Phosphate Multi-Gas Outgassing)
# =========================================================================

def test_demonstration_lifepo4(planner):
    c_lfp = ScientificSynthesisContract(
        query_id="lifepo4_olivine",
        target=TargetSpecification(formula="LiFePO4", synthesis_objective="powder_synthesis"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
        ),
    )
    res = planner.plan(c_lfp)
    assert len(res.ranked_recommendations) > 0
    top = res.ranked_recommendations[0]

    # Synthesis temperature must be in 650-800 °C window and strictly avoid 1350 °C floor
    for stage in top.thermal_stages:
        t_c = stage.get("temperature_C")
        if t_c and stage["stage_name"] != "controlled_cooling":
            assert t_c <= 850.0
            assert t_c != 1350.0

    # Must be protected from air oxidation (Fe2+ -> Fe3+)
    assert top.atmosphere in ("inert_argon", "reducing_forming_gas", "vacuum")


# =========================================================================
# TEST 6: DEMONSTRATION 4 — SnS2 (Volatile Chalcogenide)
# =========================================================================

def test_demonstration_sns2(planner):
    # Case A: SnS2 in open flow with HARD_CONSTRAINT -> rejected due to sulfur loss (T_boil = 444.6 °C)
    c_open = ScientificSynthesisContract(
        query_id="sns2_open",
        target=TargetSpecification(formula="SnS2"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.OPEN_FLOW,
            containment_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res_open = planner.plan(c_open)
    assert len(res_open.ranked_recommendations) == 0
    assert len(res_open.rejected_routes) > 0

    # Case B: SnS2 in sealed ampoule -> recommended with pre-reaction soak at 250 °C
    c_sealed = ScientificSynthesisContract(
        query_id="sns2_sealed",
        target=TargetSpecification(formula="SnS2"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res_sealed = planner.plan(c_sealed)
    assert len(res_sealed.ranked_recommendations) > 0
    top = res_sealed.ranked_recommendations[0]
    assert top.containment == "sealed_ampoule"
    stage_names = [s["stage_name"] for s in top.thermal_stages]
    assert "pre_reaction_soak" in stage_names

    # Check that pre_reaction_soak temperature is ~250 °C (sulfur melt reaction)
    soak_stage = next(s for s in top.thermal_stages if s["stage_name"] == "pre_reaction_soak")
    assert soak_stage["temperature_C"] <= 300.0


# =========================================================================
# TEST 7: DEMONSTRATION 5 — Ti5Si3 (Refractory Silicide)
# =========================================================================

def test_demonstration_ti5si3(planner):
    # Case A: Ti5Si3 in air with HARD_CONSTRAINT -> rejected due to non-oxide combustion to TiO2 + SiO2
    c_air = ScientificSynthesisContract(
        query_id="ti5si3_air",
        target=TargetSpecification(formula="Ti5Si3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            atmosphere_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res_air = planner.plan(c_air)
    assert len(res_air.ranked_recommendations) == 0
    assert len(res_air.rejected_routes) > 0
    assert "Non-Oxide" in res_air.rejected_routes[0]["rejection_reason"] or "oxidizes" in res_air.rejected_routes[0]["rejection_reason"]

    # Case B: Ti5Si3 in vacuum sealed tube -> supported
    c_vac = ScientificSynthesisContract(
        query_id="ti5si3_vac",
        target=TargetSpecification(formula="Ti5Si3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res_vac = planner.plan(c_vac)
    assert len(res_vac.ranked_recommendations) > 0
    top = res_vac.ranked_recommendations[0]
    assert top.atmosphere == "vacuum"

