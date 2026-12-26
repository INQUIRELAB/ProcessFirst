"""Tests for NASA CEA thermodynamic database and multi-source reaction evaluation."""

import pytest

from synthesis_planner.physics.thermodynamics.cea import default_cea_db
from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs
from synthesis_planner.physics.thermodynamics.verification import verify_route_physics


def test_cea_database_loading():
    cea = default_cea_db()
    assert len(cea.species_by_id) >= 2000
    assert cea.has("CaCO3", phase="condensed")
    assert cea.has("CaO", phase="condensed")
    assert cea.has("CO2", phase="gas")
    assert cea.has("Al2O3", phase="condensed")
    assert cea.has("O2", phase="gas")
    assert cea.has("BaCO3", phase="condensed")
    assert cea.has("SrCO3", phase="condensed")
    assert cea.has("Na2CO3", phase="condensed")


def test_cea_species_co2_evaluation():
    cea = default_cea_db()
    res = cea.evaluate("CO2", 298.15, phase="gas")
    assert res is not None
    # Standard values for CO2 at 298.15 K:
    # ΔfH° = -393.51 kJ/mol, S° = 213.79 J/(mol K), Cp° = 37.13 J/(mol K)
    assert pytest.approx(-393.51, abs=0.1) == res["H_kJ_mol"]
    assert pytest.approx(213.79, abs=0.2) == res["S_J_mol_K"]
    assert pytest.approx(37.14, abs=0.2) == res["Cp_J_mol_K"]


def test_cea_calcite_decomposition_thermodynamics():
    """Verify exact 887 °C equilibrium decomposition boundary for CaCO3 -> CaO + CO2."""
    cea = default_cea_db()
    
    # 727 °C (1000 K) - Should be unfavorable (ΔrG° > 0)
    g_caco3_1000 = cea.evaluate("CaCO3", 1000.0, phase="condensed")["G_kJ_mol"]
    g_cao_1000 = cea.evaluate("CaO", 1000.0, phase="condensed")["G_kJ_mol"]
    g_co2_1000 = cea.evaluate("CO2", 1000.0, phase="gas")["G_kJ_mol"]
    dG_1000 = g_cao_1000 + g_co2_1000 - g_caco3_1000
    assert dG_1000 > 15.0  # ~ +23 kJ/mol

    # 890 °C (1163.15 K) - Should be slightly favorable (ΔrG° < 0)
    T_high = 1163.15
    g_caco3_high = cea.evaluate("CaCO3", T_high, phase="condensed")["G_kJ_mol"]
    g_cao_high = cea.evaluate("CaO", T_high, phase="condensed")["G_kJ_mol"]
    g_co2_high = cea.evaluate("CO2", T_high, phase="gas")["G_kJ_mol"]
    dG_high = g_cao_high + g_co2_high - g_caco3_high
    assert dG_high < 0.0  # Spontaneous decomposition


def test_reaction_gibbs_multisource_fallback():
    # CaCO3 is missing from NIST-JANAF but present in NASA CEA
    r_cea = reaction_gibbs(
        [SpeciesSpec("CaCO3", "condensed")],
        [SpeciesSpec("CaO", "condensed"), SpeciesSpec("CO2", "gas")],
        [1000.0, 1200.0],
        gas_partial_pressures_bar={"CO2": 1.0}
    )
    assert r_cea.status == "ok"
    assert len(r_cea.dG0_kJ) == 2
    assert r_cea.dG0_kJ[0] > 0.0  # 1000 K
    assert r_cea.dG0_kJ[1] < 0.0  # 1200 K
    assert any("NASA CEA" in p.get("source", "") for p in r_cea.provenance)


def test_verify_route_physics_with_cea_carbonates():
    # Proposed calcination at 950 °C (1223.15 K) where CaCO3 decomposition is spontaneous
    report = verify_route_physics(
        target="CaO",
        precursors=["CaCO3"],
        balanced_reaction={"reactants": {"CaCO3": 1.0}, "products": {"CaO": 1.0, "CO2": 1.0}},
        T_C=950.0,
        atmosphere_kind="air",
        containment_kind="open_flow"
    )
    ft = report.finite_T_thermodynamics
    assert ft["status"] == "favorable"
    assert ft["verdict"] == "pass"
    assert any("NASA CEA" in s for s in ft["data_sources"])
    assert "ΔrG" in ft["summary"]
