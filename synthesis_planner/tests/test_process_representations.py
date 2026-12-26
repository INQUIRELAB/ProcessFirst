"""Tests for process-specific physical representations connecting generative and physics layers."""

from __future__ import annotations

import pytest

from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.physics.process_representations import (
    build_process_physical_representation,
    evaluate_substrate_compatibility,
    expand_precursor_formula,
    recover_nonoxide_conservation,
)


def test_ald_organometallic_conservation_and_properties():
    # Expanded AlMe3 -> Al(CH3)3 and H2O balances cleanly with CH4 byproduct
    assert expand_precursor_formula("AlMe3") == "Al(CH3)3"
    rep = build_process_physical_representation(
        target="Al2O3",
        precursors=["AlMe3", "H2O"],
        method_family=NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION.value,
        T_C=250.0,
        duration_min=30.0,
        pressure_mtorr=1000.0,
        atmosphere_kind="vacuum",
    )
    assert rep.balanced_ok is True
    assert rep.accepted is True
    assert rep.containment_kind == "ald_reactor"


def test_bulk_conservation_recovery_for_carbide_hoalc3():
    # Raw proposal missing C triggers deterministic non-oxide recovery when allowed
    rec, ok = recover_nonoxide_conservation("Ho(AlC)3", ["Al", "Ho"], NOMADMethodFamily.BULK_SOLID_STATE.value, "inert")
    assert ok is True
    assert set(rec) == {"Al", "C", "Ho"}

    rep_blocked = build_process_physical_representation(
        target="Ho(AlC)3",
        precursors=["Al", "Ho"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=1500.0,
        duration_min=720.0,
        atmosphere_kind="inert",
        allow_conservation_recovery=False,
    )
    assert rep_blocked.balanced_ok is False
    assert rep_blocked.accepted is False
    assert "ELEMENTAL_CONSERVATION_VIOLATION" in rep_blocked.rejection_reasons

    rep_rec = build_process_physical_representation(
        target="Ho(AlC)3",
        precursors=["Al", "Ho"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=1500.0,
        duration_min=720.0,
        atmosphere_kind="inert",
        allow_conservation_recovery=True,
    )
    assert rep_rec.conservation_recovered is True
    assert rep_rec.balanced_ok is True
    assert rep_rec.accepted is True
    assert set(rep_rec.effective_precursors) == {"Al", "C", "Ho"}


def test_restored_calcination_specificity_and_ampoule_containment():
    # Carbonate synthesis triggers preliminary_calcination and avoids trivial penalty
    rep_carb = build_process_physical_representation(
        target="BaTiO3",
        precursors=["BaCO3", "TiO2"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=1200.0,
        duration_min=480.0,
        atmosphere_kind="air",
    )
    assert "preliminary_calcination" in rep_carb.steps
    assert rep_carb.containment_kind == "open_flow"
    assert rep_carb.balanced_ok is True

    # Anhydrous refractory oxides do NOT trigger bogus calcination
    rep_ox = build_process_physical_representation(
        target="Ta1.5Ti0.75Ni0.75O6",
        precursors=["NiO", "Ta2O5", "TiO2"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=1150.0,
        duration_min=240.0,
        atmosphere_kind="air",
    )
    assert "preliminary_calcination" not in rep_ox.steps

    # Volatile chalcogenide triggers sealed_ampoule + pre_reaction_soak
    rep_te = build_process_physical_representation(
        target="CrTe3",
        precursors=["Cr", "Te"],
        method_family=NOMADMethodFamily.BULK_SOLID_STATE.value,
        T_C=850.0,
        duration_min=1800.0,
        atmosphere_kind="inert",
    )
    assert rep_te.containment_kind == "sealed_ampoule"
    assert "pre_reaction_soak" in rep_te.steps


def test_pvd_plume_and_substrate_thermal_ceiling():
    rep = build_process_physical_representation(
        target="ZnO",
        precursors=["ZnO"],
        method_family=NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
        T_C=700.0,
        duration_min=30.0,
        pressure_mtorr=50.0,
        atmosphere_kind="oxygen",
        substrate_material="Glass",
    )
    assert rep.substrate_compatibility["compatible"] is False
    assert rep.T_C < 550.0  # Lowered automatically below soda-lime glass softening ceiling
    assert rep.process_observables["plume_regime"] in ("ballistic", "thermalized_plume", "collisional_diffusive")
