"""Tests for solid-state diffusion kinetics and Tammann boundary verification."""

import pytest

from synthesis_planner.physics.kinetics.melting_points import (
    get_precursor_melting_point_K,
    get_refractory_bottleneck,
)
from synthesis_planner.physics.kinetics.verification import verify_route_kinetics
from synthesis_planner.physics.thermodynamics.verification import verify_route_physics


def test_precursor_melting_points():
    # Elements
    assert pytest.approx(1811.0, abs=1.0) == get_precursor_melting_point_K("Fe")
    assert pytest.approx(933.5, abs=1.0) == get_precursor_melting_point_K("Al")
    assert pytest.approx(1941.0, abs=1.0) == get_precursor_melting_point_K("Ti")

    # Refractory oxides
    assert pytest.approx(2988.0, abs=1.0) == get_precursor_melting_point_K("ZrO2")
    assert pytest.approx(2345.0, abs=1.0) == get_precursor_melting_point_K("Al2O3")
    assert pytest.approx(2116.0, abs=1.0) == get_precursor_melting_point_K("TiO2")
    assert pytest.approx(2686.0, abs=1.0) == get_precursor_melting_point_K("Er2O3")

    # Precursor salts
    assert pytest.approx(1163.0, abs=1.0) == get_precursor_melting_point_K("CaCO3")
    assert pytest.approx(1074.0, abs=1.0) == get_precursor_melting_point_K("NaCl")


def test_refractory_bottleneck_detection():
    precursors = ["Er2O3", "Fe3O4", "Mn3O4"]
    bottleneck = get_refractory_bottleneck(precursors)
    assert bottleneck is not None
    fmla, tm_k = bottleneck
    assert fmla == "Er2O3"
    assert pytest.approx(2686.0, abs=1.0) == tm_k


def test_tammann_rule_screening():
    # Er2O3 has Tm = 2686 K (2413 °C), T_Tammann = 1343 K (1070 °C)
    precursors = ["Er2O3", "Fe3O4", "Mn3O4"]

    # Attempt at 600 °C (below Tammann threshold 1070 °C) -> Must fail
    res_low = verify_route_kinetics(
        target="ErMnFeO4",
        precursors=precursors,
        T_C=600.0,
        duration_h=12.0
    )
    assert res_low.tammann_passed is False
    assert res_low.status == "frozen_kinetics"
    assert res_low.verdict == "fail"
    assert "below the Tammann threshold" in res_low.summary

    # Attempt at 1200 °C (above Tammann threshold 1070 °C) -> Diffusion active
    res_high = verify_route_kinetics(
        target="ErMnFeO4",
        precursors=precursors,
        T_C=1200.0,
        duration_h=12.0
    )
    assert res_high.tammann_passed is True
    assert res_high.verdict in ("pass", "warn")
    assert res_high.final_conversion_alpha > 0.0


def test_diffusion_progress_completion():
    # BaTiO3 synthesis from BaCO3 + TiO2 at 1150 °C for 8 h
    res = verify_route_kinetics(
        target="BaTiO3",
        precursors=["BaCO3", "TiO2"],
        T_C=1150.0,
        duration_h=8.0
    )
    assert res.tammann_passed is True
    assert res.verdict == "pass"
    assert res.status == "diffusion_completed"
    assert res.final_conversion_alpha >= 0.95


def test_verify_route_physics_integration():
    # Full physics guard call including kinetics
    report = verify_route_physics(
        target="BaTiO3",
        precursors=["BaCO3", "TiO2"],
        balanced_reaction={"reactants": {"BaCO3": 1.0, "TiO2": 1.0}, "products": {"BaTiO3": 1.0, "CO2": 1.0}},
        T_C=1150.0,
        duration_h=8.0,
    )
    kin = report.kinetics
    assert kin["status"] == "diffusion_completed"
    assert kin["verdict"] == "pass"
    assert kin["tammann_passed"] is True
    assert "kinetics" in report.to_dict()


def test_frozen_kinetics_hard_blocks_route():
    # Trying to synthesize ErMnFeO4 at 500 °C (physically impossible solid-state reaction)
    report = verify_route_physics(
        target="ErMnFeO4",
        precursors=["Er2O3", "Fe3O4", "Mn3O4"],
        balanced_reaction={"reactants": {"Er2O3": 0.5, "Fe3O4": 0.333, "Mn3O4": 0.333}, "products": {"ErMnFeO4": 1.0}},
        T_C=500.0,
        duration_h=10.0,
    )
    assert report.kinetics["status"] == "frozen_kinetics"
    assert report.kinetics["verdict"] == "fail"
    assert report.overall_verification["all_mandatory_checks_passed"] is False
    assert any("Solid-state kinetics failure" in r for r in report.overall_verification["open_risks"])
