"""Final Numerical Regression Test Suite.

Verifies:
1. Balanced accuracy accounting and cohort metrics across Full (N=80), Qualified (N=68),
   and Source-Verified Positive (N=22) cohorts.
2. Ginstling–Brounshtein (D4) radius scaling, limiting conversion, and dimensional consistency (SCENARIO_ONLY).
3. Crystalline CrO2(cr) decomposition finite-temperature thermodynamics and oxygen partial pressure correction.
4. Production guard decision semantics and MISSING_PHASE_DATA handling.
"""

import math
import pytest
from scipy.optimize import brentq

from synthesis_planner.physics.kinetics.solid_state import (
    reaction_progress,
    TemperatureProgram,
    MODELS
)
from synthesis_planner.physics.thermodynamics.cea import default_cea_db
from synthesis_planner.physics.thermodynamics.reactions import reaction_gibbs, SpeciesSpec


# ==============================================================================
# 1. COHORT PERFORMANCE & BALANCED ACCURACY REGRESSION
# ==============================================================================

def compute_metrics(tp: int, fp: int, fn: int, tn: int):
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (sens + spec)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "Sensitivity": sens,
        "Specificity": spec,
        "Balanced_Accuracy": bal_acc,
        "MCC": mcc
    }


def test_full_cohort_accounting():
    """Verify Full Cohort (40 supported, 40 negative).

    TP=39, FN=1, TN=17, FP=23.
    Sensitivity = 97.50%, Specificity = 42.50%, Balanced Accuracy = 70.00%.
    """
    m = compute_metrics(tp=39, fp=23, fn=1, tn=17)
    assert m["Sensitivity"] == pytest.approx(0.975, abs=1e-4)
    assert m["Specificity"] == pytest.approx(0.425, abs=1e-4)
    assert m["Balanced_Accuracy"] == pytest.approx(0.7000, abs=1e-4)
    assert m["MCC"] == pytest.approx(0.4794, abs=1e-3)


def test_qualified_cohort_accounting():
    """Verify Qualified Cohort (40 supported, 28 proven negative).

    TP=39, FN=1, TN=17, FP=11.
    Sensitivity = 97.50%, Specificity = 60.71%, Balanced Accuracy = 79.11%.
    """
    m = compute_metrics(tp=39, fp=11, fn=1, tn=17)
    assert m["Sensitivity"] == pytest.approx(0.975, abs=1e-4)
    assert m["Specificity"] == pytest.approx(17.0 / 28.0, abs=1e-4)
    assert m["Balanced_Accuracy"] == pytest.approx(0.5 * (0.975 + 17.0 / 28.0), abs=1e-4)
    assert round(m["Balanced_Accuracy"] * 100, 2) == 79.11
    assert m["MCC"] == pytest.approx(0.6487, abs=1e-3)


def test_strict_source_verified_cohort():
    """Verify Strict Source-Verified Positive Cohort (N=22).

    TP=21, FN=1 (nt_pos_005 CsNbW2O9 rejected).
    Sensitivity = 21/22 = 95.45%.
    """
    # Paired with 28 proven contradictions:
    m_proven = compute_metrics(tp=21, fp=11, fn=1, tn=17)
    assert m_proven["Sensitivity"] == pytest.approx(21.0 / 22.0, abs=1e-4)
    assert m_proven["Specificity"] == pytest.approx(17.0 / 28.0, abs=1e-4)
    assert round(m_proven["Balanced_Accuracy"] * 100, 2) == 78.08
    assert m_proven["MCC"] == pytest.approx(0.5808, abs=1e-3)

    # Paired with full 40 negative cohort:
    m_full = compute_metrics(tp=21, fp=23, fn=1, tn=17)
    assert m_full["Sensitivity"] == pytest.approx(21.0 / 22.0, abs=1e-4)
    assert m_full["Specificity"] == pytest.approx(17.0 / 40.0, abs=1e-4)
    assert round(m_full["Balanced_Accuracy"] * 100, 2) == 68.98
    assert m_full["MCC"] == pytest.approx(0.4001, abs=1e-3)


# ==============================================================================
# 2. GINSTLING–BROUNSHTEIN RADIUS SENSITIVITY & SCENARIO REGRESSION
# ==============================================================================

def g_d4(alpha: float) -> float:
    """Ginstling–Brounshtein (D4) integral form: g(alpha) = 1 - 2*alpha/3 - (1-alpha)**(2/3)."""
    return 1.0 - 2.0 * alpha / 3.0 - (1.0 - alpha) ** (2.0 / 3.0)


def test_ginstling_brounshtein_radius_scaling():
    """Verify g(alpha) is proportional to 1/r^2 at fixed conditions (SCENARIO_ONLY)."""
    prog = TemperatureProgram.isothermal_with_ramp(
        T_hold_K=1673.15,
        hold_s=10.0 * 3600.0,
        ramp_K_per_s=5.0 / 60.0
    )
    D0 = 1e-4
    Ea = 467700.0

    res_10 = reaction_progress("D4", prog, D0, Ea, 1.0e-6)
    alpha_10 = res_10.final_alpha
    assert alpha_10 == pytest.approx(0.3690, abs=1e-3)

    g_10 = g_d4(alpha_10)

    # Test conversion at r = 0.4 um
    res_04 = reaction_progress("D4", prog, D0, Ea, 0.4e-6)
    alpha_04 = res_04.final_alpha
    g_04 = g_d4(alpha_04)

    # Ratio g(0.4) / g(1.0) must equal (1.0 / 0.4)^2 = 6.25
    assert (g_04 / g_10) == pytest.approx((1.0 / 0.4) ** 2, rel=1e-2)

    # Crucial finding: alpha at 0.4 um is ~77.8%, NOT 96.8%
    assert alpha_04 == pytest.approx(0.7776, abs=1e-2)
    assert alpha_04 < 0.85, "Claimed 96.8% conversion at r=0.4 um is unphysical"

    # Test conversion at r = 0.3 um
    res_03 = reaction_progress("D4", prog, D0, Ea, 0.3e-6)
    assert res_03.final_alpha == pytest.approx(0.9230, abs=1e-2)

    # Reconcile exact radius required for 96.8% conversion: r must be ~0.269 um
    res_target = reaction_progress("D4", prog, D0, Ea, 0.2688e-6)
    assert res_target.final_alpha == pytest.approx(0.9678, abs=2e-3)

    # Test conversion at r = 0.25 um
    res_025 = reaction_progress("D4", prog, D0, Ea, 0.25e-6)
    assert res_025.final_alpha == pytest.approx(0.9899, abs=2e-3)


def test_ginstling_brounshtein_limiting_behavior():
    """Verify limiting behavior and monotonicity of D4 model."""
    assert g_d4(0.0) == pytest.approx(0.0, abs=1e-12)
    assert g_d4(1.0) == pytest.approx(1.0 / 3.0, abs=1e-12)

    # Monotonicity check
    alphas = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
    g_vals = [g_d4(a) for a in alphas]
    for i in range(len(g_vals) - 1):
        assert g_vals[i] < g_vals[i + 1]


# ==============================================================================
# 3. CrO2 FINITE-TEMPERATURE THERMODYNAMICS & PRESSURE CORRECTION
# ==============================================================================

def test_cro2_solid_decomposition_thermodynamics():
    """Verify CrO2(cr) -> 0.5 Cr2O3(cr) + 0.25 O2(g) using authentic Barin & Platzki (1995, p. 573) data.

    Linear Cp fit: Cp(T) = 94.5585 + 0.017154 * T J/(mol K).
    Within tabulated range at 600 K: ΔrG(air) = +8.59 kJ/mol.
    Extrapolated to 873.15 K (600 °C): ΔrG(air) = +5.81 kJ/mol per mol CrO2 (+11.61 kJ/mol per 2 mol reaction).
    Refutes earlier -7.60 kJ/mol proxy artifact.
    """
    T = 873.15  # 600 °C
    T0 = 298.15

    # Authentic Barin parameters from Table 4-23 and Table 4-24:
    a = 94.5585
    b = 0.017154
    dH_cro2 = a * (T - T0) + 0.5 * b * (T**2 - T0**2)  # J/mol
    dS_cro2 = a * math.log(T / T0) + b * (T - T0)       # J/(mol K)

    h_cro2 = -597894.0 + dH_cro2
    s_cro2 = 51.045 + dS_cro2

    # Elemental references from JANAF at 873.15 K:
    # Cr(cr): H-H298 = 15701 J/mol, S = 52.294 J/(mol K)
    # O2(g):  H-H298 = 18326 J/mol, S = 238.854 J/(mol K)
    dh_cr = 15701.11
    s_cr = 52.294
    dh_o2 = 18326.49
    s_o2 = 238.854

    dfH_cro2 = (h_cro2 - dh_cr - dh_o2) / 1000.0  # kJ/mol
    dfS_cro2 = s_cro2 - s_cr - s_o2               # J/(mol K)
    dfG_cro2 = dfH_cro2 - (T * dfS_cro2 / 1000.0) # kJ/mol

    assert dfH_cro2 == pytest.approx(-571.77, abs=0.5)
    assert dfS_cro2 == pytest.approx(-128.64, abs=0.5)
    assert dfG_cro2 == pytest.approx(-459.46, abs=0.5)

    # JANAF Cr2O3(cr) dfG at 873.15 K: -901.627 kJ/mol
    dfG_cr2o3 = -901.627
    drG_standard = 0.5 * dfG_cr2o3 - dfG_cro2
    assert drG_standard == pytest.approx(8.64, abs=0.5)

    # Oxygen partial pressure correction: pO2 = 0.2095 bar
    R = 8.31446e-3  # kJ/(mol K)
    dG_press = 0.25 * R * T * math.log(0.2095)
    assert dG_press == pytest.approx(-2.84, abs=0.1)

    drG_air = drG_standard + dG_press
    assert drG_air == pytest.approx(5.81, abs=0.5)

    # Stoichiometric scaling check (2 mol CrO2 basis):
    drG_2mol = 2.0 * drG_air
    assert drG_2mol == pytest.approx(11.61, abs=1.0)


# ==============================================================================
# 4. DECISION SEMANTICS & MISSING PHASE DATA HANDLING
# ==============================================================================

def test_missing_phase_data_semantics():
    """Verify that phase-strict lookup raises MISSING_PHASE_DATA rather than substituting gas."""
    cea = default_cea_db()

    # Querying solid CrO2 must NOT return gaseous CrO2
    assert cea.has("CrO2", phase="condensed") is False, "CrO2 condensed phase must not match gaseous records"
    assert cea.get("CrO2", phase="condensed") is None, "CrO2 condensed lookup must return None"
    assert cea.has("CrO2", phase="gas") is True, "CrO2 gaseous phase is present in CEA"

    # Reaction gibbs evaluation must return MISSING_PHASE_DATA for solid CrO2
    res = reaction_gibbs(
        reactants=[SpeciesSpec("CrO2", "condensed")],
        products=[SpeciesSpec("Cr2O3", "condensed"), SpeciesSpec("O2", "gas")],
        temperatures_K=[873.15],
        coefficients={"CrO2": -1.0, "Cr2O3": 0.5, "O2": 0.25}
    )
    assert res.status == "missing_data"
    assert "MISSING_PHASE_DATA" in res.message
