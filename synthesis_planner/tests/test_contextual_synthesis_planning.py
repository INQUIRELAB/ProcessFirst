"""Comprehensive Functional Tests for Context-Aware, Physics-Guided Synthesis Planning.

Tests:
1. Scientific synthesis contract, field-level provenance, and constraint classifications.
2. Physics-based reasoning knowledge layer (redox, decomposition, volatility, kinetics, polymorphs).
3. Reaction pathway graph construction and multi-source candidate generation.
4. Physics-guided route refinement engine under user hard constraints.
5. Chemically conditioned thermal scheduling.
6. Three working chemical demonstrations:
   - BaTiO3: precursor chemistry, decarbonation, and powder vs pellet processing.
   - VO2: target polymorph, oxygen environment, and room-temperature phase.
   - Bi2Se3: volatile chalcogenide, containment, and ampoule pre-reaction soak.
"""

import pytest

from synthesis_planner.agents.planner.context_planner import (
    ContextAwareSynthesisPlanner,
    RankedSynthesisRecommendation,
)
from synthesis_planner.agents.planner.reaction_graph import (
    MultiSourcePathwayGenerator,
    ReactionPathwayGraph,
)
from synthesis_planner.agents.planner.refinement import (
    PhysicsGuidedRefiner,
)
from synthesis_planner.agents.planner.thermal_reasoning import (
    ChemicallyConditionedScheduler,
)
from synthesis_planner.agents.state.scientific_input import (
    AtmosphereKind,
    ConstraintType,
    ContainmentKind,
    EnvironmentSpecification,
    EquipmentLimits,
    KineticSpecification,
    PhysicalPhase,
    PrecursorInput,
    ProcessingStageKind,
    ProvenanceSource,
    ScientificSynthesisContract,
    SynthesisMethod,
    TargetSpecification,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.knowledge.engine import PhysicsReasoningEngine


@pytest.fixture(scope="module")
def resources():
    return Resources()


@pytest.fixture(scope="module")
def reasoning_engine():
    return PhysicsReasoningEngine()


@pytest.fixture(scope="module")
def planner(resources):
    return ContextAwareSynthesisPlanner(resources=resources)


# =========================================================================
# TEST 1: SCIENTIFIC SYNTHESIS CONTRACT
# =========================================================================

def test_scientific_synthesis_contract_and_provenance():
    contract = ScientificSynthesisContract(
        query_id="test_contract",
        target=TargetSpecification(
            formula="BaTiO3",
            desired_phase=PhysicalPhase.POLYCRYSTALLINE_CERAMIC,
            cooling_final_phase="tetragonal_ferroelectric",
            heating_phase="cubic_perovskite",
            synthesis_objective="dense_sintered_pellet",
            provenance=ProvenanceSource.USER_SPECIFIED,
            constraint_type=ConstraintType.HARD_CONSTRAINT,
        ),
        precursors=[
            PrecursorInput(
                formula="BaCO3",
                in_lab_inventory=True,
                provenance=ProvenanceSource.USER_SPECIFIED,
                constraint_type=ConstraintType.HARD_CONSTRAINT,
            ),
            PrecursorInput(
                formula="TiO2",
                in_lab_inventory=True,
                provenance=ProvenanceSource.USER_SPECIFIED,
                constraint_type=ConstraintType.HARD_CONSTRAINT,
            ),
        ],
        equipment=EquipmentLimits(
            max_temperature_C=1500.0,
            constraint_type=ConstraintType.HARD_CONSTRAINT,
        ),
    )

    # Verify hard constraint detection
    assert contract.is_hard_constraint("target") is True
    assert contract.is_hard_constraint("equipment") is True
    hard = contract.get_hard_constraints()
    assert hard["target"] == "BaTiO3"
    assert hard["equipment_max_T_C"] == 1500.0
    assert "BaCO3" in hard["precursors_fixed"]
    assert "TiO2" in hard["precursors_fixed"]

    # Verify optimization variables
    opt_vars = contract.get_optimization_variables()
    assert "primary_temperature_C" in opt_vars
    assert "stages" in opt_vars

    # Verify conversion to legacy UserQuery
    uq = contract.to_legacy_user_query()
    assert uq.target == "BaTiO3"
    assert uq.max_T_C == 1500.0
    assert "BaCO3" in uq.available_precursors


# =========================================================================
# TEST 2: PHYSICS REASONING KNOWLEDGE LAYER
# =========================================================================

def test_physics_reasoning_redox(reasoning_engine):
    # VO2 in air at 600 °C: spontaneously oxidizes to V2O5
    redox_air = reasoning_engine.evaluate_redox_compatibility(
        target_formula="VO2",
        precursors=["V2O3", "V2O5"],
        atmosphere_kind=AtmosphereKind.AIR,
        pO2_bar=0.2095,
        T_C=600.0,
    )
    assert redox_air["is_compatible"] is False
    assert redox_air["failure_mechanism"] == "ATMOSPHERIC_OXIDATION"
    assert redox_air["oxidizing_product"] == "V2O5"

    # VO2 in inert argon at 600 °C: stable
    redox_inert = reasoning_engine.evaluate_redox_compatibility(
        target_formula="VO2",
        precursors=["V2O3", "V2O5"],
        atmosphere_kind=AtmosphereKind.INERT_ARGON,
        pO2_bar=1e-6,
        T_C=600.0,
    )
    assert redox_inert["is_compatible"] is True
    assert redox_inert["failure_mechanism"] is None


def test_physics_reasoning_decomposition(reasoning_engine):
    # BaCO3 + TiO2 for sintered pellet: evolves CO2, requires loose-powder calcination
    dec = reasoning_engine.evaluate_precursor_decomposition(
        precursors=["BaCO3", "TiO2"],
        atmosphere_kind=AtmosphereKind.AIR,
        containment_kind=ContainmentKind.OPEN_FLOW,
        synthesis_objective="dense_sintered_pellet",
    )
    assert dec["has_decomposing_precursors"] is True
    assert "CO2" in dec["gases_evolved"]
    assert dec["requires_calcination_stage"] is True
    assert dec["pellet_rupture_risk"] is True

    # BaO + TiO2: stable oxides, no decarbonation needed
    dec_ox = reasoning_engine.evaluate_precursor_decomposition(
        precursors=["BaO", "TiO2"],
        atmosphere_kind=AtmosphereKind.AIR,
        containment_kind=ContainmentKind.OPEN_FLOW,
        synthesis_objective="dense_sintered_pellet",
    )
    assert dec_ox["has_decomposing_precursors"] is False
    assert dec_ox["pellet_rupture_risk"] is False


def test_physics_reasoning_volatility(reasoning_engine):
    # Bi2Se3 in open flow at 800 °C: Se boils off (P_vap > 2 bar > 1 bar)
    vol_open = reasoning_engine.evaluate_volatility_and_containment(
        target_formula="Bi2Se3",
        precursors=["Bi", "Se"],
        T_C=800.0,
        containment_kind=ContainmentKind.OPEN_FLOW,
    )
    assert vol_open["is_compatible"] is False
    assert vol_open["failure_mechanism"] == "VOLATILIZATION_LOSS"

    # Bi2Se3 in sealed ampoule at 800 °C: vapor contained
    vol_sealed = reasoning_engine.evaluate_volatility_and_containment(
        target_formula="Bi2Se3",
        precursors=["Bi", "Se"],
        T_C=800.0,
        containment_kind=ContainmentKind.SEALED_AMPOULE,
    )
    assert vol_sealed["is_compatible"] is True
    assert vol_sealed["containment"] == "sealed_ampoule"


def test_physics_reasoning_kinetics(reasoning_engine):
    # Spinel MgAl2O4 at 500 °C: exergonic but kinetically frozen
    kin_500 = reasoning_engine.evaluate_kinetic_feasibility(
        target_formula="MgAl2O4",
        precursors=["MgO", "Al2O3"],
        T_C=500.0,
        duration_h=12.0,
        particle_radius_um=1.0,
    )
    assert kin_500["is_kinetically_feasible"] is False
    assert kin_500["failure_mechanism"] == "KINETIC_DIFFUSION_FREEZE"
    assert kin_500["predicted_conversion"] < 0.05

    # Spinel MgAl2O4 at 1400 °C: above Tammann threshold, diffusion active
    kin_1400 = reasoning_engine.evaluate_kinetic_feasibility(
        target_formula="MgAl2O4",
        precursors=["MgO", "Al2O3"],
        T_C=1400.0,
        duration_h=12.0,
        particle_radius_um=1.0,
    )
    assert kin_1400["is_kinetically_feasible"] is True


def test_physics_reasoning_polymorph(reasoning_engine):
    # BaTiO3 cubic high-T to tetragonal room-T
    poly = reasoning_engine.evaluate_cooling_and_polymorph(
        target_spec=TargetSpecification(formula="BaTiO3", cooling_final_phase="tetragonal_ferroelectric"),
    )
    assert poly["has_polymorphic_transition"] is True
    assert poly["high_temperature_phase"] == "cubic_perovskite"
    assert poly["room_temperature_phase"] == "tetragonal_ferroelectric"
    assert poly["recommended_cooling_method"] == "furnace_cool"


# =========================================================================
# TEST 3: REACTION PATHWAY GRAPH
# =========================================================================

def test_reaction_pathway_graph():
    graph = ReactionPathwayGraph(target_formula="BaTiO3")
    graph.add_species("BaCO3", phase="condensed_solid", role="precursor")
    graph.add_species("TiO2", phase="condensed_solid", role="precursor")
    graph.add_species("CO2", phase="gas", role="byproduct")

    # Add 2-stage transformation
    graph.add_transformation(
        reactants=["BaCO3", "TiO2"],
        products=["BaO", "TiO2", "CO2"],
        balanced_equation="BaCO3 + TiO2 -> BaO + TiO2 + CO2",
        reaction_type="calcination_decarbonation",
        stage_name="calcination",
        temperature_C=950.0,
        gases_evolved=["CO2"],
    )
    graph.add_transformation(
        reactants=["BaO", "TiO2"],
        products=["BaTiO3"],
        balanced_equation="BaO + TiO2 -> BaTiO3",
        reaction_type="sintering_reaction",
        stage_name="sintering",
        temperature_C=1350.0,
    )

    pathways = graph.get_pathways_to_target()
    assert len(pathways) > 0
    p = pathways[0]
    assert p["pathway_type"] == "two_stage_pathway"
    assert len(p["stages"]) == 2
    assert p["stages"][0]["stage_name"] == "calcination"
    assert p["stages"][1]["stage_name"] == "sintering"


# =========================================================================
# TEST 4: PHYSICS-GUIDED ROUTE REFINEMENT
# =========================================================================

def test_refiner_resolves_unconstrained_redox(reasoning_engine):
    refiner = PhysicsGuidedRefiner(reasoning_engine=reasoning_engine)
    # Atmosphere is soft PREFERENCE: refiner can switch it
    contract = ScientificSynthesisContract(
        query_id="refine_vo2",
        target=TargetSpecification(formula="VO2"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.PREFERENCE,
        ),
    )
    refined_c, refined_p, refined_t, proposals, err = refiner.diagnose_and_refine(
        contract, ["V2O3", "V2O5"], temperature_C=600.0, duration_h=12.0
    )
    assert err is None
    assert len(proposals) > 0
    assert refined_c.environment.atmosphere == AtmosphereKind.INERT_ARGON
    assert proposals[0].action_type == "SWITCH_ATMOSPHERE"


def test_refiner_blocks_hard_constraint_violation(reasoning_engine):
    refiner = PhysicsGuidedRefiner(reasoning_engine=reasoning_engine)
    # Atmosphere is HARD_CONSTRAINT: refiner cannot violate researcher constraint
    contract = ScientificSynthesisContract(
        query_id="hard_vo2",
        target=TargetSpecification(formula="VO2"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    refined_c, refined_p, refined_t, proposals, err = refiner.diagnose_and_refine(
        contract, ["V2O3", "V2O5"], temperature_C=600.0, duration_h=12.0
    )
    assert err is not None
    assert "User Hard Constraint" in err


# =========================================================================
# TEST 5: CHEMICALLY CONDITIONED SCHEDULER
# =========================================================================

def test_conditioned_scheduler_inserts_stages(resources, reasoning_engine):
    scheduler = ChemicallyConditionedScheduler(resources, reasoning_engine)

    # BaCO3 for dense pellet -> inserts calcination stage
    contract_pellet = ScientificSynthesisContract(
        query_id="test_sched_pellet",
        target=TargetSpecification(formula="BaTiO3", synthesis_objective="dense_sintered_pellet"),
    )
    prog_pellet = scheduler.build_thermal_schedule(contract_pellet, ["BaCO3", "TiO2"])
    stage_names = [s.stage_name for s in prog_pellet.stages]
    assert "calcination" in stage_names
    assert "sintering" in stage_names
    assert "controlled_cooling" in stage_names

    # Bi2Se3 in sealed ampoule -> inserts pre-reaction soak
    contract_bi = ScientificSynthesisContract(
        query_id="test_sched_bi",
        target=TargetSpecification(formula="Bi2Se3"),
        environment=EnvironmentSpecification(atmosphere=AtmosphereKind.VACUUM, containment=ContainmentKind.SEALED_AMPOULE),
    )
    prog_bi = scheduler.build_thermal_schedule(contract_bi, ["Bi", "Se"])
    stage_names_bi = [s.stage_name for s in prog_bi.stages]
    assert "pre_reaction_soak" in stage_names_bi
    assert "synthesis_reaction" in stage_names_bi


# =========================================================================
# TEST 6: SYSTEM 1 DEMONSTRATION — BaTiO3
# =========================================================================

def test_demonstration_system_batio3(planner):
    # Case 1A: Powder synthesis in air
    c_powder = ScientificSynthesisContract(
        query_id="batio3_powder",
        target=TargetSpecification(formula="BaTiO3", synthesis_objective="powder_synthesis"),
    )
    res_powder = planner.plan(c_powder)
    assert len(res_powder.ranked_recommendations) > 0
    top_p = res_powder.ranked_recommendations[0]
    assert top_p.target_formula == "BaTiO3"
    assert top_p.decision_outcome in ("SUPPORTED_BY_AVAILABLE_CHECKS", "REVIEW_REQUIRED")

    # Case 1B: Dense pellet sintering from carbonate -> calcination stage present
    c_pellet = ScientificSynthesisContract(
        query_id="batio3_pellet",
        target=TargetSpecification(formula="BaTiO3", synthesis_objective="dense_sintered_pellet"),
        precursors=[
            PrecursorInput(formula="BaCO3", in_lab_inventory=True, constraint_type=ConstraintType.HARD_CONSTRAINT),
            PrecursorInput(formula="TiO2", in_lab_inventory=True, constraint_type=ConstraintType.HARD_CONSTRAINT),
        ],
    )
    res_pellet = planner.plan(c_pellet)
    assert len(res_pellet.ranked_recommendations) > 0
    top_pellet = res_pellet.ranked_recommendations[0]
    stages = [s["stage_name"] for s in top_pellet.thermal_stages]
    assert "calcination" in stages
    assert "sintering" in stages

    # Case 1C: Oxide precursors (BaO + TiO2) -> direct sintering, no calcination needed
    c_oxide = ScientificSynthesisContract(
        query_id="batio3_oxide",
        target=TargetSpecification(formula="BaTiO3", synthesis_objective="dense_sintered_pellet"),
        precursors=[
            PrecursorInput(formula="BaO", in_lab_inventory=True, constraint_type=ConstraintType.HARD_CONSTRAINT),
            PrecursorInput(formula="TiO2", in_lab_inventory=True, constraint_type=ConstraintType.HARD_CONSTRAINT),
        ],
    )
    res_oxide = planner.plan(c_oxide)
    top_ox = res_oxide.ranked_recommendations[0]
    stages_ox = [s["stage_name"] for s in top_ox.thermal_stages]
    assert "calcination" not in stages_ox
    assert "sintering" in stages_ox


# =========================================================================
# TEST 7: SYSTEM 2 DEMONSTRATION — VO2
# =========================================================================

def test_demonstration_system_vo2(planner):
    # Case 2A: VO2 in open air with HARD_CONSTRAINT -> rejected
    c_air = ScientificSynthesisContract(
        query_id="vo2_air",
        target=TargetSpecification(formula="VO2", cooling_final_phase="M1_monoclinic_insulating"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.AIR,
            containment=ContainmentKind.OPEN_FLOW,
            atmosphere_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res_air = planner.plan(c_air)
    assert len(res_air.ranked_recommendations) == 0
    assert len(res_air.rejected_routes) > 0
    assert "spontaneously oxidizes in air" in res_air.rejected_routes[0]["rejection_reason"]

    # Case 2B: VO2 in inert argon / sealed ampoule -> recommended with M1 phase
    c_inert = ScientificSynthesisContract(
        query_id="vo2_inert",
        target=TargetSpecification(formula="VO2", cooling_final_phase="M1_monoclinic_insulating"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res_inert = planner.plan(c_inert)
    assert len(res_inert.ranked_recommendations) > 0
    top_vo2 = res_inert.ranked_recommendations[0]
    assert top_vo2.atmosphere == "inert_argon"
    assert top_vo2.desired_final_phase == "M1_monoclinic_insulating"


# =========================================================================
# TEST 8: SYSTEM 3 DEMONSTRATION — Bi2Se3
# =========================================================================

def test_demonstration_system_bi2se3(planner):
    # Case 3A: Bi2Se3 in open flow with HARD_CONSTRAINT -> rejected due to Se boil-off
    c_open = ScientificSynthesisContract(
        query_id="bi2se3_open",
        target=TargetSpecification(formula="Bi2Se3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.INERT_ARGON,
            containment=ContainmentKind.OPEN_FLOW,
            containment_constraint=ConstraintType.HARD_CONSTRAINT,
        ),
    )
    res_open = planner.plan(c_open)
    assert len(res_open.ranked_recommendations) == 0
    assert len(res_open.rejected_routes) > 0
    assert "boils off in open flow" in res_open.rejected_routes[0]["rejection_reason"]

    # Case 3B: Bi2Se3 in sealed ampoule -> recommended with pre-reaction soak stage
    c_sealed = ScientificSynthesisContract(
        query_id="bi2se3_sealed",
        target=TargetSpecification(formula="Bi2Se3"),
        environment=EnvironmentSpecification(
            atmosphere=AtmosphereKind.VACUUM,
            containment=ContainmentKind.SEALED_AMPOULE,
        ),
    )
    res_sealed = planner.plan(c_sealed)
    assert len(res_sealed.ranked_recommendations) > 0
    top_bi = res_sealed.ranked_recommendations[0]
    assert top_bi.containment == "sealed_ampoule"
    stages = [s["stage_name"] for s in top_bi.thermal_stages]
    assert "pre_reaction_soak" in stages

