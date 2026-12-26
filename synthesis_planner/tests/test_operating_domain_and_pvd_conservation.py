"""Tests enforcing PVD conservation distinction, operating-domain boundaries,
asymmetric LOO DFT residual uncertainty propagation, and post-clamp feasibility."""

from __future__ import annotations

import numpy as np
import pytest

from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.process.process_precursor_selector import ProcessPrecursorSelector
from synthesis_planner.models.process.process_predictor import (
    N_PROCESS_INPUT_DIMS,
    ProcessPrediction,
    ProcessProtocolPredictor,
)
from synthesis_planner.paths import CHECKPOINT_DIR
from synthesis_planner.physics.operating_domain import (
    classify_open_system_pvd_conservation,
    resolve_ald_temperature_window,
)
from synthesis_planner.physics.process_representations import build_process_physical_representation
from synthesis_planner.physics.thermodynamics.solution_thermo import (
    evaluate_process_physics,
    get_hull_residual_distribution,
)


def _dummy_stage1(mf: str, t_c: float, atm: str = "vacuum", p_mtorr: float | None = 100.0) -> ProcessPrediction:
    return ProcessPrediction(
        target="Al2O3",
        method_family=mf,
        method_probabilities={mf: 1.0},
        atmosphere_kind=atm,
        atmosphere_probabilities={atm: 1.0},
        operation_probabilities={},
        predicted_steps=[f"{mf}_deposition"],
        primary_temperature_C=t_c,
        pre_heating_temperature_C=None,
        primary_duration_min=30.0,
        growth_pressure_mtorr=p_mtorr,
        growth_per_cycle_A=0.8,
    )


def test_pvd_conservation_distinguishes_flux_conditional_and_deficit():
    # 1. Exact source-to-film / LP balanced PLD target -> quantitative_flux_conserved (accepted)
    res_exact = classify_open_system_pvd_conservation(
        target="SrTiO3",
        expanded_precursors=["SrTiO3"],
        lp_balanced_ok=True,
        atmosphere_kind="oxygen",
        method_family=NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
    )
    assert res_exact["conservation_status"] == "quantitative_flux_conserved"
    assert res_exact["accepted"] is True

    # 2a. Multi-source co-sputtering without flux specs -> conditional (unconstrained inter-source fluxes)
    rep_cond = build_process_physical_representation(
        target="Cu0.38Ga0.22In0.40Se2",
        precursors=["Cu", "Ga", "In", "Se"],
        method_family=NOMADMethodFamily.SPUTTER_DEPOSITION.value,
        T_C=450.0,
        duration_min=60.0,
        pressure_mtorr=5.0,
        atmosphere_kind="inert",
    )
    assert rep_cond.accepted is False
    assert rep_cond.conditionally_accepted is True
    assert rep_cond.conservation_status == "source_available_flux_unconstrained"

    # 2b. LP-unbalanced multi-compound sputter target (Cu2S + SrS -> CuSSr) -> LP balanced_ok NOT relaxed (False), still conditional!
    rep_lp_false = build_process_physical_representation(
        target="CuSSr",
        precursors=["Cu2S", "SrS"],
        method_family=NOMADMethodFamily.SPUTTER_DEPOSITION.value,
        T_C=400.0,
        duration_min=60.0,
        pressure_mtorr=10.0,
        atmosphere_kind="inert",
    )
    assert rep_lp_false.balanced_ok is False  # Inviolable LP conservation flag NOT relaxed
    assert rep_lp_false.accepted is False
    assert rep_lp_false.conditionally_accepted is True
    assert rep_lp_false.conservation_status == "source_available_flux_unconstrained"

    # 3. Same combinatorial sputter WITH matching explicit quantitative source fluxes -> accepted
    rep_flux_ok = build_process_physical_representation(
        target="Cu0.38Ga0.22In0.40Se2",
        precursors=["Cu", "Ga", "In", "Se"],
        method_family=NOMADMethodFamily.SPUTTER_DEPOSITION.value,
        T_C=450.0,
        duration_min=60.0,
        pressure_mtorr=5.0,
        atmosphere_kind="inert",
        source_fluxes={"Cu": 0.38, "Ga": 0.22, "In": 0.40, "Se": 2.0},
    )
    assert rep_flux_ok.conservation_status == "quantitative_flux_conserved"
    assert rep_flux_ok.accepted is True

    # 4. Mismatched explicit flux -> hard rejected (unresolved_composition_feasibility)
    rep_flux_bad = build_process_physical_representation(
        target="Cu0.38Ga0.22In0.40Se2",
        precursors=["Cu", "Ga", "In", "Se"],
        method_family=NOMADMethodFamily.SPUTTER_DEPOSITION.value,
        T_C=450.0,
        duration_min=60.0,
        pressure_mtorr=5.0,
        atmosphere_kind="inert",
        source_fluxes={"Cu": 0.80, "Ga": 0.10, "In": 0.10, "Se": 2.0},
    )
    assert rep_flux_bad.conservation_status == "unresolved_composition_feasibility"
    assert rep_flux_bad.accepted is False
    assert rep_flux_bad.conditionally_accepted is False

    # 5. Elemental deficit (metal sputter targets for an oxide in strict inert argon w/o O2) -> hard rejected
    rep_no_o2 = build_process_physical_representation(
        target="Zn0.75Mg0.25O",
        precursors=["Zn", "Mg"],
        method_family=NOMADMethodFamily.SPUTTER_DEPOSITION.value,
        T_C=300.0,
        duration_min=30.0,
        pressure_mtorr=5.0,
        atmosphere_kind="inert",
    )
    assert rep_no_o2.conservation_status == "unresolved_composition_feasibility"
    assert rep_no_o2.accepted is False
    assert rep_no_o2.conditionally_accepted is False


def test_operating_domain_enforces_ood_rejection_and_ald_temp_override():
    fmean = np.zeros(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    fstd = np.ones(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    cmean = np.array([650.0, 450.0, 2.0, 1.0, 0.8], dtype=np.float32)
    cstd = np.array([200.0, 150.0, 1.0, 1.0, 0.3], dtype=np.float32)
    proc_pred = ProcessProtocolPredictor(fmean, fstd, cmean, cstd)
    sel = ProcessPrecursorSelector(
        vocab=["AlMe3", "ZnEt2", "BaCO3", "TiO2"],
        vocab_elements=[("Al", "C", "H"), ("Zn", "C", "H"), ("Ba", "C", "O"), ("Ti", "O")],
        feat_mean=fmean[: N_PROCESS_INPUT_DIMS - 5],
        feat_std=fstd[: N_PROCESS_INPUT_DIMS - 5],
        cond_stats={"T_mean": 650.0, "T_std": 200.0, "logP_mean": 1.0, "logP_std": 1.0},
        coreactant_vocab=["__none__", "H2O", "O2 plasma"],
        coreactant_elements=[(), ("H", "O"), ("O",)],
    )
    planner = ProcessFirstSynthesisPlanner(proc_pred, sel)

    # Unsupported solution / flux / CVT / quench requests MUST abstain cleanly (never fall back to bulk ceramic)
    for ood_method in ("sol_gel", "hydrothermal", "molten_flux_growth", "chemical_vapor_transport", "melt_quenching"):
        out = planner.plan("BaTiO3", override_method_family=ood_method)
        assert out["status"] == "OUT_OF_DOMAIN_ABSTAINED"
        assert out["abstained"] is True
        assert out["accepted_route"] is None
        assert out["best_route"] is None

    out_form = planner.plan("BaTiO3", desired_product_form="single_crystal_flux")
    assert out_form["status"] == "OUT_OF_DOMAIN_ABSTAINED"
    assert out_form["abstained"] is True

    # ALD Stage 1 neural temperature (600 C bias) MUST NOT be returned as recommended temperature:
    # - ZnEt2 has a curated AtomicLimits window (150-240 C) -> overrides to 195.0 C
    st1_ald = _dummy_stage1(NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value, t_c=600.0)
    rep_zno_ald = build_process_physical_representation(
        target="ZnO",
        precursors=["ZnEt2", "H2O"],
        method_family=NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
        T_C=600.0,
        duration_min=30.0,
        pressure_mtorr=1000.0,
        atmosphere_kind="vacuum",
        stage1_pred=st1_ald,
        requested_T_C=600.0,
    )
    assert rep_zno_ald.temperature_recommendation["status"] == "CURATED_ALD_WINDOW_OVERRIDE"
    assert rep_zno_ald.temperature_recommendation["suppressed_neural_T_C"] == 600.0
    assert 150.0 <= rep_zno_ald.T_C <= 240.0
    assert rep_zno_ald.accepted is True

    # - AlMe3 lacks curated window in ald_precursor_properties.json -> abstains T_C (NEVER emits 600 C!)
    rep_al_ald = build_process_physical_representation(
        target="Al2O3",
        precursors=["AlMe3", "H2O"],
        method_family=NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
        T_C=600.0,
        duration_min=30.0,
        pressure_mtorr=1000.0,
        atmosphere_kind="vacuum",
        stage1_pred=st1_ald,
        requested_T_C=600.0,
    )
    assert rep_al_ald.temperature_recommendation["abstained"] is True
    assert rep_al_ald.temperature_recommendation["recommended_T_C"] is None
    assert rep_al_ald.to_physics_dict()["T_C"] is None
    assert rep_al_ald.accepted is False
    assert rep_al_ald.conditionally_accepted is True

    # MBE Tier 3 abstains numeric T even if Stage 1 generated a number
    rep_mbe = build_process_physical_representation(
        target="SrTiO3",
        precursors=["Sr", "Ti", "O3"],
        method_family=NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value,
        T_C=750.0,
        duration_min=30.0,
        pressure_mtorr=1e-4,
        atmosphere_kind="oxygen",
    )
    assert rep_mbe.temperature_recommendation["abstained"] is True
    assert rep_mbe.to_physics_dict()["T_C"] is None


def test_asymmetric_hull_uncertainty_and_temperature_clamping_feasibility():
    # 1. Empirical LOO DFT residual distribution must be asymmetric and negative-skewed (not ±0.2122)
    dist = get_hull_residual_distribution()
    assert dist.n_compounds >= 100
    assert dist.mean_residual_eV_atom < -0.10
    assert dist.frac_negative > 0.80
    q10, q90 = dist.quantiles_eV_atom["q10"], dist.quantiles_eV_atom["q90"]
    assert abs(q10) > 3.0 * abs(q90)

    # Propagated reaction ΔG for convex_hull_mixing target exhibits wider exergonic lower tail than upper tail
    phys_ss = evaluate_process_physics(
        target="Ba0.2Na0.8Ti0.2Nb0.8O3",
        precursors=["BaCO3", "Na2CO3", "TiO2", "Nb2O5"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=1180.0,
        atmosphere_kind="air",
    )
    unc = phys_ss.get("thermo_uncertainty")
    assert unc is not None
    assert unc["uncertainty_mode"] == "asymmetric_empirical_loo_residual_distribution"
    dg = phys_ss["delta_G_eff_kJ_mol"]
    iv_lo, iv_hi = unc["delta_G_interval_80_kJ_mol"]
    assert (dg - iv_lo) > 2.0 * (iv_hi - dg)  # Asymmetric negative-skewed propagation

    # 2. Temperature clamping to satisfy PMMA (120 C) on a 1032 C SrTiO3 PLD route MUST flag infeasible growth!
    rep_pmma = build_process_physical_representation(
        target="SrTiO3",
        precursors=["SrTiO3"],
        method_family=NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
        T_C=1032.0,
        duration_min=30.0,
        pressure_mtorr=50.0,
        atmosphere_kind="oxygen",
        substrate_material="PMMA",
        requested_T_C=1032.0,
    )
    assert rep_pmma.substrate_compatibility["compatible"] is False
    assert rep_pmma.T_C == pytest.approx(95.0)
    assert rep_pmma.growth_feasible is False
    assert rep_pmma.growth_feasibility["feasibility_status"] == "THERMALLY_INFEASIBLE_AFTER_CLAMP"
    assert "GROWTH_INFEASIBLE_AFTER_CLAMP" in rep_pmma.rejection_reasons
    assert rep_pmma.accepted is False

    # 3. Unmapped industrial substrate (Eagle 2k) must explicitly be flagged UNMAPPED rather than silently verified
    rep_eagle = build_process_physical_representation(
        target="ZnO",
        precursors=["ZnO"],
        method_family=NOMADMethodFamily.SPUTTER_DEPOSITION.value,
        T_C=300.0,
        duration_min=30.0,
        pressure_mtorr=5.0,
        atmosphere_kind="oxygen",
        substrate_material="Eagle 2k",
    )
    assert rep_eagle.substrate_compatibility["ceiling_status"] == "UNMAPPED_INDUSTRIAL_SUBSTRATE"
    assert rep_eagle.substrate_compatibility["verified_ceiling"] is False
    assert rep_eagle.kinetics["adatom_Tm_validity"] == "UNVALIDATED_Q4_HIGH_ANION_ELEMENTAL_TM"

    # 4. JANAF redox gap warning explicitly emitted on Mn3O4 / NiO
    rep_mn = build_process_physical_representation(
        target="Mn3O4",
        precursors=["MnCO3"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=1000.0,
        duration_min=240.0,
        atmosphere_kind="air",
    )
    assert rep_mn.redox["coverage_status"] == "PARTIAL_MISSING_JANAF_REDOX"
    assert "Mn" in rep_mn.redox["missing_redox_cations"]
