"""Unit & integration tests for continuous solution thermodynamics and Process-First planning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition

from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    parse_process_precursor_elements,
)
from synthesis_planner.models.process.process_predictor import (
    N_PROCESS_INPUT_DIMS,
    ProcessProtocolPredictor,
)
from synthesis_planner.physics.thermodynamics.solution_thermo import (
    compute_configurational_entropy,
    estimate_compound_thermo,
    evaluate_process_physics,
    process_chamber_partial_pressures,
)


def test_configurational_entropy_only_fractional_disorder():
    # Ordered integer stoichiometries have zero site-mixing disorder
    assert compute_configurational_entropy(Composition("ScSb")) == pytest.approx(0.0)
    assert compute_configurational_entropy(Composition("Nb18W16O93")) == pytest.approx(0.0)
    assert compute_configurational_entropy(Composition("BaTiO3")) == pytest.approx(0.0)

    # Disordered solid solution yields positive statistical-mechanics mixing entropy
    s_solid_sol = compute_configurational_entropy(Composition("Ba0.2Na0.8Ti0.2Nb0.8O3"))
    assert s_solid_sol > 10.0


def test_convex_hull_solution_thermo_coverage():
    est = estimate_compound_thermo("Ba0.2Na0.8Ti0.2Nb0.8O3", T_K=1453.15)
    assert est.status in ("exact_dft", "convex_hull_mixing")
    assert est.delta_H_f_kJ_mol is not None
    assert est.delta_H_f_kJ_mol < 0.0
    assert est.delta_S_conf_J_mol_K > 0.0
    assert est.delta_G_mix_kJ_mol is not None

    phys = evaluate_process_physics(
        target="Ba0.2Na0.8Ti0.2Nb0.8O3",
        precursors=["BaCO3", "Na2CO3", "TiO2", "Nb2O5"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE,
        T_C=1180.0,
        atmosphere_kind="air",
    )
    assert phys["balanced_ok"] is True
    assert phys["delta_G_eff_kJ_mol"] is not None


def test_process_pressure_coupling_ordering():
    pp_mbe = process_chamber_partial_pressures(NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY, atmosphere_kind="oxygen")
    pp_pld = process_chamber_partial_pressures(NOMADMethodFamily.PULSED_LASER_DEPOSITION, atmosphere_kind="oxygen", pressure_mtorr=100.0)
    pp_air = process_chamber_partial_pressures(NOMADMethodFamily.BULK_SOLID_STATE, atmosphere_kind="air")
    assert pp_mbe["O2"] < pp_pld["O2"] < pp_air["O2"]


def test_iupac_organometallic_and_mbe_channel_parsing():
    assert set(parse_process_precursor_elements("Al(NiPr2)3") or ()) == {"Al", "N", "C", "H"}
    assert set(parse_process_precursor_elements("Ti(CpMe5)(OMe)3") or ()) == {"Ti", "C", "H", "O"}
    assert set(parse_process_precursor_elements("Ti(OiPr)4") or ()) == {"Ti", "O", "C", "H"}
    assert set(parse_process_precursor_elements("ZnEt2") or ()) == {"Zn", "C", "H"}
    assert set(parse_process_precursor_elements("Sn_tip") or ()) == {"Sn"}
    assert set(parse_process_precursor_elements("O3_Nozzle_IonGauge") or ()) == {"O"}
    assert set(parse_process_precursor_elements("O2 plasma") or ()) == {"O"}
    assert parse_process_precursor_elements("subs_center") is None


def test_process_first_planner_smoke(tmp_path: Path):
    import torch

    torch.manual_seed(0)
    fmean = np.zeros(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    fstd = np.ones(N_PROCESS_INPUT_DIMS, dtype=np.float32)
    cmean = np.array([900.0, 750.0, 2.5, 1.0, 0.8], dtype=np.float32)
    cstd = np.array([200.0, 150.0, 1.0, 1.0, 0.3], dtype=np.float32)

    proc_pred = ProcessProtocolPredictor(fmean, fstd, cmean, cstd)
    proc_pred.save(tmp_path / "proc.pt")
    loaded_proc = ProcessProtocolPredictor.load(tmp_path / "proc.pt")

    vocab = ["BaCO3", "TiO2", "Ba", "Ti"]
    vocab_els = [("Ba", "C", "O"), ("Ti", "O"), ("Ba",), ("Ti",)]
    sel = ProcessPrecursorSelector(
        vocab=vocab,
        vocab_elements=vocab_els,
        feat_mean=fmean[: N_PROCESS_INPUT_DIMS - 5],
        feat_std=fstd[: N_PROCESS_INPUT_DIMS - 5],
        cond_stats={"T_mean": 900.0, "T_std": 200.0, "logP_mean": 1.0, "logP_std": 1.0},
    )
    sel.save(tmp_path / "sel.pt")
    loaded_sel = ProcessPrecursorSelector.load(tmp_path / "sel.pt")

    planner = ProcessFirstSynthesisPlanner(loaded_proc, loaded_sel)
    plan = planner.plan("BaTiO3", desired_product_form="bulk_powder", top_k_precursors=3)
    assert plan["best_route"] is not None
    assert plan["best_route"]["physics_report"]["balanced_ok"] is True
