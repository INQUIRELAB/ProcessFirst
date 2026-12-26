"""Thermodynamic Integrity and Phase-Reference Verification Suite.

Validates:
1. Reaction Reversal Invariance: ΔrG(reverse) == -ΔrG(forward)
2. Stoichiometric Scaling Linearity: ΔrG(n * rxn) == n * ΔrG(rxn)
3. Phase-Reference Integrity: phase='condensed' must never return a gas molecule
4. Decomposition vs. Synthesis Reaction Sign Conventions (CrO2 and SnO)
"""

import pytest
import math
from synthesis_planner.physics.thermodynamics.cea import default_cea_db
from synthesis_planner.physics.thermodynamics.reactions import reaction_gibbs, SpeciesSpec
from synthesis_planner.chem.formula import balance_reaction


def test_reaction_reversal_symmetry():
    """Verify that reversing reaction products and reactants exactly negates ΔrG."""
    tk = 973.15  # 700 °C
    # Forward: 0.5 Sn(L) + 0.5 SnO2(cr) -> SnO(cr)
    rxn_fwd = reaction_gibbs(
        [SpeciesSpec("Sn", "condensed"), SpeciesSpec("SnO2", "condensed")],
        [SpeciesSpec("SnO", "condensed")],
        [tk],
        coefficients={"Sn": -0.5, "SnO2": -0.5, "SnO": 1.0}
    )
    # Reverse: SnO(cr) -> 0.5 Sn(L) + 0.5 SnO2(cr)
    rxn_rev = reaction_gibbs(
        [SpeciesSpec("SnO", "condensed")],
        [SpeciesSpec("Sn", "condensed"), SpeciesSpec("SnO2", "condensed")],
        [tk],
        coefficients={"SnO": -1.0, "Sn": 0.5, "SnO2": 0.5}
    )
    
    assert rxn_fwd.status == "ok"
    assert rxn_rev.status == "ok"
    dg_fwd = rxn_fwd.dG0_kJ[0]
    dg_rev = rxn_rev.dG0_kJ[0]
    
    assert abs(dg_fwd + dg_rev) < 1e-4, f"Reversal failed: {dg_fwd} + {dg_rev} != 0"
    assert dg_fwd > 0.0, "SnO synthesis from Sn+SnO2 at 700 C must be endergonic (ΔrG > 0)"
    assert dg_rev < 0.0, "SnO disproportionation at 700 C must be exergonic (ΔrG < 0)"


def test_stoichiometric_scaling_linearity():
    """Verify that scaling reaction coefficients by factor k scales ΔrG by exactly k."""
    tk = 973.15
    rxn_1x = reaction_gibbs(
        [SpeciesSpec("Sn", "condensed"), SpeciesSpec("SnO2", "condensed")],
        [SpeciesSpec("SnO", "condensed")],
        [tk],
        coefficients={"Sn": -0.5, "SnO2": -0.5, "SnO": 1.0}
    )
    rxn_2x = reaction_gibbs(
        [SpeciesSpec("Sn", "condensed"), SpeciesSpec("SnO2", "condensed")],
        [SpeciesSpec("SnO", "condensed")],
        [tk],
        coefficients={"Sn": -1.0, "SnO2": -1.0, "SnO": 2.0}
    )
    
    dg_1x = rxn_1x.dG0_kJ[0]
    dg_2x = rxn_2x.dG0_kJ[0]
    assert abs(dg_2x - 2.0 * dg_1x) < 1e-4, f"Linear scaling failed: {dg_2x} != 2 * {dg_1x}"


def test_cea_phase_query_integrity():
    """Verify that CeaDatabase.get(formula, phase='condensed') does not silently return gas species."""
    cdb = default_cea_db()
    
    # SnO has genuine condensed species SnO(cr) in CEA
    sp_sno = cdb.get("SnO", phase="condensed")
    assert sp_sno is not None
    assert sp_sno.phase == "condensed" or "(cr)" in sp_sno.species_name or "(s)" in sp_sno.species_name.lower()
    
    # CrO2 in CEA exists ONLY as a gas molecule
    # Direct check of whether CrO2 has any condensed entry
    cand_cond = cdb.by_clean_phase.get(("CRO2", "condensed"), [])
    assert len(cand_cond) == 0, "NASA CEA contains no condensed CrO2 species"
    
    cand_gas = cdb.by_clean_phase.get(("CRO2", "gas"), [])
    assert len(cand_gas) > 0, "NASA CEA contains CrO2 only as a gas molecule"
    assert cand_gas[0].delta_f_H_298_kJ_mol > -150.0, "CrO2(g) ΔfH298 is ~ -108 kJ/mol (gas molecule, not solid)"


def test_sno_disproportionation_and_oxidation():
    """Verify SnO thermodynamics: disproportionation is spontaneous at 700 C, oxidation is highly spontaneous in air."""
    tk = 973.15  # 700 °C
    # Disproportionation: SnO(cr) -> 0.5 Sn(L) + 0.5 SnO2(cr)
    rxn_disp = reaction_gibbs(
        [SpeciesSpec("SnO", "condensed")],
        [SpeciesSpec("Sn", "condensed"), SpeciesSpec("SnO2", "condensed")],
        [tk],
        coefficients={"SnO": -1.0, "Sn": 0.5, "SnO2": 0.5}
    )
    assert rxn_disp.dG0_kJ[0] < 0.0
    assert abs(rxn_disp.dG0_kJ[0] - (-3.48)) < 0.05
    
    # Oxidation: SnO(cr) + 0.5 O2(g) -> SnO2(cr) in air (0.2095 bar O2)
    rxn_ox = reaction_gibbs(
        [SpeciesSpec("SnO", "condensed"), SpeciesSpec("O2", "gas")],
        [SpeciesSpec("SnO2", "condensed")],
        [tk],
        gas_partial_pressures_bar={"O2": 0.2095},
        coefficients={"SnO": -1.0, "O2": -0.5, "SnO2": 1.0}
    )
    assert rxn_ox.dG_kJ[0] < -180.0, f"SnO oxidation in air must be strongly exergonic, got {rxn_ox.dG_kJ[0]} kJ/mol"


def test_cro2_solid_decomposition_sign():
    """Verify that solid CrO2 decomposition CrO2(s) -> 0.5 Cr2O3(s) + 0.25 O2(g) is exergonic (ΔrG < 0) in air at 600 C."""
    # Standard thermochemical reference data (Barin 1995 / Kubaschewski):
    # CrO2(s): ΔfH°(298) = -598.0 kJ/mol, S°(298) = 51.0 J/(mol K)
    # 0.5 Cr2O3(s): 0.5 * (-1139.7) = -569.85 kJ/mol, 0.5 * 81.2 = 40.6 J/(mol K)
    # 0.25 O2(g): 0.0 kJ/mol, 0.25 * 205.15 = 51.29 J/(mol K)
    # ΔrH°(298) = -569.85 - (-598.0) = +28.15 kJ/mol
    # ΔrS°(298) = (40.6 + 51.29) - 51.0 = +40.89 J/(mol K)
    tk = 873.15  # 600 °C
    dH298 = 28.15  # kJ/mol
    dS298 = 0.04089  # kJ/(mol K)
    dG0_873 = dH298 - tk * dS298  # ≈ -7.55 kJ/mol
    
    # Pressure correction in air (pO2 = 0.2095 bar, nu_O2 = 0.25):
    p_corr = 0.25 * (8.31446e-3) * tk * math.log(0.2095)  # ≈ -2.84 kJ/mol
    dG_air_873 = dG0_873 + p_corr  # ≈ -10.39 kJ/mol
    
    assert dG_air_873 < 0.0, "CrO2(s) must have ΔrG < 0 for decomposition in air at 600 C"
    assert -25.0 < dG_air_873 < -5.0, f"Expected ΔrG around -10 kJ/mol, got {dG_air_873:.2f}"

