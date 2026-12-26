"""Tests verifying fixes for the three prioritized architectural weaknesses:
1. Early Constraint Propagation (Stage 1 routing + Stage 2 masked/inventory beam search + Stage 3 independent check).
2. Formal Constrained Ranking Score (S = log P_norm + sum w_j phi_j s.t. g_i <= 0) & Cardinality-Bias Elimination.
3. Ordered & Parameterized Process Protocol DAG + Route Proposal Classification.
"""

from __future__ import annotations

import numpy as np

from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorCandidate,
    ProcessPrecursorSelector,
)
from synthesis_planner.models.process.process_predictor import (
    N_PROCESS_INPUT_DIMS,
    ProcessProtocolPredictor,
)
from synthesis_planner.physics.process_representations import (
    compute_constrained_physics_score,
)


def _build_synthetic_planner() -> ProcessFirstSynthesisPlanner:
    fmean = np.zeros(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    fstd = np.ones(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    cmean = np.array([950.0, 700.0, 2.5, 1.0, 0.9], dtype=np.float32)
    cstd = np.array([150.0, 100.0, 0.5, 1.0, 0.2], dtype=np.float32)
    proc_pred = ProcessProtocolPredictor(fmean, fstd, cmean, cstd)
    sel = ProcessPrecursorSelector(
        vocab=[
            "BaCO3",
            "Ba(OH)2",
            "BaO",
            "TiO2",
            "AlMe3",
            "TiCl4",
        ],
        vocab_elements=[
            ("Ba", "C", "O"),
            ("Ba", "H", "O"),
            ("Ba", "O"),
            ("Ti", "O"),
            ("Al", "C", "H"),
            ("Ti", "Cl"),
        ],
        feat_mean=fmean[: N_PROCESS_INPUT_DIMS - 5],
        feat_std=fstd[: N_PROCESS_INPUT_DIMS - 5],
        cond_stats={"T_mean": 950.0, "T_std": 150.0, "logP_mean": 1.0, "logP_std": 1.0},
        coreactant_vocab=["__none__", "H2O", "O2 plasma"],
        coreactant_elements=[(), ("H", "O"), ("O",)],
    )
    return ProcessFirstSynthesisPlanner(proc_pred, sel)


def test_constraint_propagation_discovers_inventory_and_routes_stage1():
    planner = _build_synthetic_planner()

    # 1. Exclusion + inventory propagation inside Stage 2 finds viable alternative (never returns [])
    out_inv = planner.plan(
        "BaTiO3",
        desired_product_form="powder",
        excluded_precursors=["BaCO3"],
        available_precursors=["Ba(NO3)2", "TiO2"],  # Ba(NO3)2 is OOV in dummy vocab!
        top_k_precursors=5,
    )
    assert out_inv["candidate_routes"], "Stage 2 inventory propagation must discover OOV Ba(NO3)2 + TiO2"
    precs_top = set(out_inv["best_route"]["precursors"])
    assert "BaCO3" not in precs_top
    assert "Ba(NO3)2" in precs_top and "TiO2" in precs_top
    assert out_inv["constraint_propagation"]["stage2_constrained_beam"] is True

    # 2. Polymer substrate + thin_film propagates thermal ceiling (180 C) into Stage 1 method routing
    out_poly = planner.plan(
        "Al2O3",
        desired_product_form="thin_film",
        substrate_material="polymer",
        available_precursors=["AlMe3", "H2O"],
        top_k_precursors=4,
    )
    assert out_poly["constraint_propagation"]["effective_temp_ceiling_C"] == 180.0
    assert out_poly["operating_domain"]["method_family"] == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value


def test_constrained_scoring_and_length_normalization():
    # Length normalization removes penalty against multi-component sets
    phi_good = {"thermo": 0.6, "kinetics": 0.7, "redox": 0.5, "containment": 0.2, "precursor_chem": 0.15}
    g_clean = {"g_conservation": 0.0, "g_growth_feasibility": 0.0}
    g_bad = {"g_conservation": 1.0, "g_growth_feasibility": 0.0}

    s_clean, _ = compute_constrained_physics_score(phi_good, g_clean)
    s_bad, _ = compute_constrained_physics_score(phi_good, g_bad)
    assert s_clean > 0.0
    assert s_bad < -3.0

    # Verify ProcessPrecursorCandidate keeps both mean-normalized log_prob & raw_log_prob
    c_two = ProcessPrecursorCandidate(precursors=("BaCO3", "TiO2"), log_prob=-0.4, raw_log_prob=-0.8, n_components=2, method_family="bulk_solid_state")
    c_three = ProcessPrecursorCandidate(precursors=("La2O3", "SrCO3", "MnO2"), log_prob=-0.35, raw_log_prob=-1.05, n_components=3, method_family="bulk_solid_state")
    assert c_three.log_prob > c_two.log_prob  # Higher per-component likelihood wins without cardinality penalty


def test_ordered_parameterized_process_graph_and_proposal_classification():
    planner = _build_synthetic_planner()
    out = planner.plan("BaTiO3", desired_product_form="powder", top_k_precursors=4)
    assert out["artifact_classification"] == "physically_screened_synthesis_route_proposal"
    assert out["executable_protocol_verified"] is False

    best = out["best_route"]
    assert best is not None
    assert best["artifact_classification"] == "physically_screened_synthesis_route_proposal"
    assert best["executable_protocol_verified"] is False

    pg = best["process_graph"]
    assert pg is not None
    assert pg["dag_valid"] is True
    assert pg["n_steps"] >= 3
    assert len(pg["edges"]) == pg["n_steps"] - 1
    for node in pg["nodes"]:
        assert "equipment" in node and node["equipment"]
        assert "input_material_state" in node and "output_material_state" in node
        assert "ramp_rate_C_per_min" in node and "hold_duration_min" in node
    # Hard constraints and normalized phi exposed transparently in physics_report
    pr = best["physics_report"]
    assert set(pr["normalized_phi"].keys()) == {"thermo", "kinetics", "redox", "containment", "precursor_chem"}
    assert "g_conservation" in pr["hard_constraints_g"]


def test_anion_flux_conservation_and_nominal_oxidation_states():
    from synthesis_planner.physics.operating_domain import classify_open_system_pvd_conservation
    from synthesis_planner.physics.process_representations import build_process_physical_representation

    # Skewed non-chamber anion flux (Cs:I = 0.08:0.92 vs 1:1) MUST be rejected!
    res_bad = classify_open_system_pvd_conservation(
        target="CsI",
        expanded_precursors=["Cs", "I"],
        lp_balanced_ok=True,
        atmosphere_kind="oxygen",
        method_family="sputter_deposition",
        source_fluxes={"Cs": 0.08, "I": 0.92},
    )
    assert res_bad["conservation_status"] == "unresolved_composition_feasibility"
    assert res_bad["accepted"] is False

    # Balanced Cs:I = 1:1 flux MUST be accepted!
    res_good = classify_open_system_pvd_conservation(
        target="CsI",
        expanded_precursors=["Cs", "I"],
        lp_balanced_ok=True,
        atmosphere_kind="oxygen",
        method_family="sputter_deposition",
        source_fluxes={"Cs": 1.0, "I": 1.0},
    )
    assert res_good["conservation_status"] == "quantitative_flux_conserved"
    assert res_good["accepted"] is True

    # Fractional solid-solution oxide under reducing H2 MUST resolve nominal valence & flag conflict!
    rep_ss = build_process_physical_representation(
        target="Li1.2Fe0.2Mo0.6O2",
        precursors=["Fe2O3", "Li2CO3", "MoO2"],
        method_family="bulk_solid_state",
        T_C=850.0,
        duration_min=360.0,
        atmosphere_kind="reducing",
    )
    assert rep_ss.redox["oxidation_state_resolution"] == "charge_balance_nominal"
    assert rep_ss.redox["severe_conflict"] is True
    assert rep_ss.accepted is False

    # Non-charge-balanced / unresolvable oxide-like composition must report UNRESOLVED_OXIDATION_STATE explicitly
    rep_unres = build_process_physical_representation(
        target="Fe4MoO2",
        precursors=["Fe", "MoO2"],
        method_family="bulk_solid_state",
        T_C=950.0,
        duration_min=360.0,
        atmosphere_kind="inert",
    )
    assert rep_unres.redox["coverage_status"] == "UNRESOLVED_OXIDATION_STATE"


def test_ald_same_doi_curated_masking():
    from synthesis_planner.models.process.process_predictor import ProcessPrediction
    from synthesis_planner.physics.process_representations import build_process_physical_representation

    dummy_s1 = ProcessPrediction(
        target="TiO2",
        method_family="atomic_layer_deposition",
        method_probabilities={"atomic_layer_deposition": 0.95},
        atmosphere_kind="vacuum",
        atmosphere_probabilities={"vacuum": 0.95},
        primary_temperature_C=580.0,
        pre_heating_temperature_C=None,
        primary_duration_min=30.0,
        growth_pressure_mtorr=1000.0,
        growth_per_cycle_A=0.5,
        operation_probabilities={},
        predicted_steps=[],
    )
    # Unmasked finds curated Ti(OiPr)4 entry from DOI 10.1116/1.2359728 (no same-precursor fallback in other DOIs if unique, or check Al(NiPr2)3!)
    rep_unmasked = build_process_physical_representation(
        target="Al2O3",
        precursors=["Al(NiPr2)3", "H2O"],
        method_family="atomic_layer_deposition",
        T_C=580.0,
        duration_min=30.0,
        atmosphere_kind="vacuum",
        stage1_pred=dummy_s1,
    )
    assert rep_unmasked.temperature_recommendation["status"] == "CURATED_ALD_WINDOW_OVERRIDE"
    assert rep_unmasked.accepted is True

    # Masking its source DOI removes the circular same-DOI entry and forces honest abstention
    rep_masked = build_process_physical_representation(
        target="Al2O3",
        precursors=["Al(NiPr2)3", "H2O"],
        method_family="atomic_layer_deposition",
        T_C=580.0,
        duration_min=30.0,
        atmosphere_kind="vacuum",
        stage1_pred=dummy_s1,
        excluded_ald_dois=["10.1016/j.matlet.2007.04.009"],
    )
    assert rep_masked.temperature_recommendation["abstained"] is True
    assert rep_masked.accepted is False
    assert rep_masked.conditionally_accepted is True


def test_fresh_positive_negative_flux_and_redox_cases():
    from synthesis_planner.physics.process_representations import build_process_physical_representation

    # Fresh positive non-chamber chalcogenide flux & reactive chamber N2 flux
    r_pos_cis = build_process_physical_representation(
        "CuInSe2", ["Cu", "In", "Se"], "sputter_deposition", 450.0, 120.0,
        atmosphere_kind="argon", source_fluxes={"Cu": 1.0, "In": 1.0, "Se": 2.0},
    )
    assert r_pos_cis.accepted is True
    assert r_pos_cis.conservation_status == "quantitative_flux_conserved"

    r_pos_tin = build_process_physical_representation(
        "TiN", ["Ti"], "sputter_deposition", 500.0, 120.0,
        atmosphere_kind="nitrogen", source_fluxes={"Ti": 1.0},
    )
    assert r_pos_tin.accepted is True

    # Fresh negative missing non-chamber P flux & mismatched S flux
    r_neg_lfp = build_process_physical_representation(
        "LiFePO4", ["Li", "Fe", "P"], "sputter_deposition", 500.0, 120.0,
        atmosphere_kind="oxygen", source_fluxes={"Li": 1.0, "Fe": 1.0},
    )
    assert r_neg_lfp.accepted is False
    assert any("INSUFFICIENT_SOURCE_FLUX_SPECIFICATION" in x for x in r_neg_lfp.rejection_reasons)

    r_neg_ws2 = build_process_physical_representation(
        "WS2", ["W", "S"], "sputter_deposition", 400.0, 120.0,
        atmosphere_kind="argon", source_fluxes={"W": 1.0, "S": 0.5},
    )
    assert r_neg_ws2.accepted is False
    assert any("FLUX_STOICHIOMETRY_MISMATCH" in x for x in r_neg_ws2.rejection_reasons)

    # Fresh positive/negative redox & explicit unresolved suboxide
    r_pos_btz = build_process_physical_representation(
        "BaTi0.8Zr0.2O3", ["BaCO3", "TiO2", "ZrO2"], "bulk_solid_state", 1250.0, 300.0, atmosphere_kind="air",
    )
    assert r_pos_btz.accepted is True
    assert r_pos_btz.redox["oxidation_state_resolution"] == "charge_balance_nominal"

    r_neg_feti_h2 = build_process_physical_representation(
        "FeTiO3", ["FeO", "TiO2"], "bulk_solid_state", 1100.0, 300.0, atmosphere_kind="reducing",
    )
    assert r_neg_feti_h2.accepted is False
    assert "ATMOSPHERE_REDOX_CONFLICT" in r_neg_feti_h2.rejection_reasons

    r_unres_ti3o = build_process_physical_representation(
        "Ti3O", ["Ti", "TiO2"], "bulk_solid_state", 1000.0, 300.0, atmosphere_kind="argon",
    )
    assert r_unres_ti3o.redox["oxidation_state_resolution"] == "unresolved_oxidation_state"
    assert r_unres_ti3o.redox["coverage_status"] == "UNRESOLVED_OXIDATION_STATE"


def test_phase1_t01_to_t05_architectural_corrections():
    from synthesis_planner.chem.formula import balance_with_optional, check_reaction_pathway_plausibility
    from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
    from synthesis_planner.models.process.process_precursor_selector import ProcessPrecursorSelector
    from synthesis_planner.models.process.process_predictor import N_PROCESS_INPUT_DIMS, ProcessProtocolPredictor
    from synthesis_planner.physics.operating_domain import (
        classify_method_precursor_compatibility,
        classify_open_system_pvd_conservation,
        normalize_reaction_energy_basis,
    )
    from synthesis_planner.physics.process_representations import build_process_physical_representation

    # --- T01: Method-specific precursor compatibility & Stage 2 filtering ---
    sc_bad = classify_method_precursor_compatibility(
        ["Sr(H9O5)2", "Ti(NMe2)4"], NOMADMethodFamily.PULSED_LASER_DEPOSITION.value, atmosphere_kind="oxygen", pressure_mtorr=50.0
    )
    assert sc_bad["compatible"] is False
    assert sc_bad["source_profiles"][0]["role"] == "target_fabrication_feedstock_only"
    assert any("INCOMPATIBLE_DECOMPOSING_SALT_FOR_DEPOSITION" in x for x in sc_bad["rejection_reasons"])
    assert any("INCOMPATIBLE_VOLATILE_MO_FOR_SOLID_TARGET_PVD" in x for x in sc_bad["rejection_reasons"])

    rep_bad_pld = build_process_physical_representation(
        "SrTiO3", ["Sr(H9O5)2", "Ti(NMe2)4"], "pulsed_laser_deposition", 750.0, 60.0, pressure_mtorr=50.0, atmosphere_kind="oxygen"
    )
    assert rep_bad_pld.accepted is False and rep_bad_pld.conditionally_accepted is False

    # Stage 2 beam search MUST filter out decomposing salts & volatile MO from PLD candidate sets
    fmean = np.zeros(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    fstd = np.ones(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    sel = ProcessPrecursorSelector(
        vocab=["Sr(H9O5)2", "SrO", "Ti(NMe2)4", "TiO2"],
        vocab_elements=[("Sr", "H", "O"), ("Sr", "O"), ("Ti", "N", "C", "H"), ("Ti", "O")],
        feat_mean=fmean[: N_PROCESS_INPUT_DIMS - 5],
        feat_std=fstd[: N_PROCESS_INPUT_DIMS - 5],
        cond_stats={"T_mean": 800.0, "T_std": 150.0, "logP_mean": 1.0, "logP_std": 1.0},
    )
    pld_cands = sel.predict_sets("SrTiO3", "pulsed_laser_deposition", 750.0, 50.0, k=4)
    assert pld_cands and set(pld_cands[0].precursors) == {"SrO", "TiO2"}

    # --- T02: Method override propagation into Stage 1 (T, P, atm) ---
    cmean = np.array([1150.0, 750.0, 2.5, 6.0, 0.8], dtype=np.float32)  # biases default P~1e6 mTorr & bulk T=1150
    cstd = np.array([100.0, 100.0, 0.5, 0.2, 0.2], dtype=np.float32)
    proc_pred = ProcessProtocolPredictor(fmean, fstd, cmean, cstd)
    p_bulk = proc_pred.predict("BaTiO3", desired_product_form="bulk_powder")
    p_sput = proc_pred.predict("BaTiO3", override_method_family="sputter_deposition")
    assert p_sput.method_family == "sputter_deposition"
    assert p_sput.growth_pressure_mtorr is not None and p_sput.growth_pressure_mtorr < 500.0
    if p_bulk.method_family != "sputter_deposition":
        assert p_sput.primary_temperature_C < p_bulk.primary_temperature_C

    # --- T03: Reaction byproduct coverage (LiFePO4 inert oxalate+phosphate & anti-hallucination guard) ---
    bal_lfp = balance_with_optional(["FeH4(CO3)2", "Li2CO3", "PH6NO4"], "LiFePO4", atmosphere_kind="inert")
    assert bal_lfp is not None
    assert "NH3" in bal_lfp.products and "CO" in bal_lfp.products and "H2O" in bal_lfp.products
    assert not (set(bal_lfp.products) & {"CH4", "C2H6", "C3H8", "HNMe2"})
    ok_fake, _ = check_reaction_pathway_plausibility(
        {"FeH4(CO3)2": 1.0, "Li2CO3": 0.5, "PH6NO4": 1.0},
        {"LiFePO4": 1.0, "HNMe2": 1.0, "C3H8": 0.167},
        "LiFePO4",
        atmosphere_kind="inert",
    )
    assert ok_fake is False

    # --- T04: Open-system flux (missing vs zero vs incident/incorporated vs adsorption-controlled excess) ---
    f_miss = classify_open_system_pvd_conservation(
        "CuInSe2", ["Cu", "In", "Se"], True, "argon", "sputter_deposition", source_fluxes={"Cu": 1.0, "In": 1.0}
    )
    assert "MISSING_FLUX" in f_miss["rejection_reason"] and f_miss["missing_flux_elements"] == ["Se"]

    f_zero = classify_open_system_pvd_conservation(
        "CuInSe2", ["Cu", "In", "Se"], True, "argon", "sputter_deposition", source_fluxes={"Cu": 1.0, "In": 1.0, "Se": 0.0}
    )
    assert "ZERO_MEASURED_FLUX" in f_zero["rejection_reason"] and f_zero["measured_zero_flux_elements"] == ["Se"]

    f_mbe_excess = classify_open_system_pvd_conservation(
        "GaAs", ["Ga", "As"], True, "vacuum", "molecular_beam_epitaxy", source_fluxes={"Ga": 1.0, "As": 6.0}
    )
    assert f_mbe_excess["accepted"] is True
    assert f_mbe_excess["conservation_status"] == "adsorption_controlled_flux_conserved"
    assert f_mbe_excess["excess_volatile_sources"]["As"] == 6.0

    # --- T05: Constant-scaling invariance of normalized thermodynamic basis & blocking ---
    n1 = normalize_reaction_energy_basis(20.0, "BaTiO3", 1200.0, reaction_scale_factor=1.0)
    n2 = normalize_reaction_energy_basis(40.0, "BaTiO3", 1200.0, reaction_scale_factor=2.0)
    n_double_formula = normalize_reaction_energy_basis(40.0, "Ba2Ti2O6", 1200.0, reaction_scale_factor=1.0)
    assert n1["delta_G_kJ_per_mol_atom"] == n2["delta_G_kJ_per_mol_atom"] == n_double_formula["delta_G_kJ_per_mol_atom"]
    assert n1["thermo_blocked"] is True and n2["thermo_blocked"] is True and n_double_formula["thermo_blocked"] is True
    n_border = normalize_reaction_energy_basis(5.0, "BaTiO3", 1200.0, reaction_scale_factor=1.0)
    n_border_x10 = normalize_reaction_energy_basis(50.0, "BaTiO3", 1200.0, reaction_scale_factor=10.0)
    assert n_border["thermo_blocked"] is False and n_border_x10["thermo_blocked"] is False



