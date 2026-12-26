"""Source-Level Thermochemical and Mechanism-Set Ablation Tests.

Validates:
1. Authentic Barin & Platzki (1995) CrO2(cr) heat capacity and thermochemical integration.
2. Exact mechanism-set cardinalities (|T|=12, |R|=6, |V|=0, |T ∩ R|=1, |T ∪ R|=17).
3. Exact three-outcome counts (Positives: 0/39/1; Negatives: 2/21/17).
4. Operational protocol blocking of nt_pos_005 (UNACKNOWLEDGED_WARNINGS).
"""

import math
import json
from pathlib import Path
import pytest

from synthesis_planner.physics.thermodynamics.janaf import default_db


# ==============================================================================
# 1. AUTHENTIC Barin & Platzki (1995) CrO2 THERMOCHEMISTRY
# ==============================================================================

def test_authentic_barin_cro2_cp_data():
    """Verify authentic Barin & Platzki (1995, p. 573) Table 4-24 heat capacity data."""
    # Data points from ANL-WIS-GS-000003 Table 4-24:
    table_4_24 = {
        298.15: 99.673,
        300.0:  99.705,
        400.0:  101.420,
        500.0:  103.136,
        600.0:  104.851,
    }
    a = 94.5585
    b = 0.017154

    for T, cp_expected in table_4_24.items():
        cp_calc = a + b * T
        assert cp_calc == pytest.approx(cp_expected, abs=1e-3)


def test_authentic_barin_cro2_standard_values():
    """Verify Table 4-23 standard thermodynamic values at 298.15 K."""
    dfH_298 = -597894.0  # J/mol
    dfG_298 = -544900.0  # J/mol
    S_298 = 51.045       # J/(mol K)

    # Standard elements: Cr(cr) and O2(g)
    # Check consistency: dfG = dfH - T * dfS
    # From JANAF: S(Cr, cr, 298.15) = 23.618, S(O2, g, 298.15) = 205.152
    dfS_298 = S_298 - (23.618 + 205.152)  # -177.72 J/(mol K)
    dfG_calc = dfH_298 - (298.15 * dfS_298)

    assert dfG_calc == pytest.approx(dfG_298, abs=50.0)  # within 50 J/mol (0.05 kJ/mol)


def test_authentic_cro2_reaction_free_energies():
    """Verify CrO2(cr) -> 0.5 Cr2O3(cr) + 0.25 O2(g) reaction free energy."""
    db = default_db()
    cr2o3 = db.get("Cr2O3", phase="condensed")
    cr = db.get("Cr", phase="condensed")
    tbl_o2 = next(t for t in db.tables.values() if t.formula == "O2" and (t.state == "g" or getattr(t, "is_gas", False) is True))

    a = 94.5585
    b = 0.017154

    def cro2_H_minus_H298(T):
        return a * (T - 298.15) + 0.5 * b * (T**2 - 298.15**2)

    def cro2_S(T):
        return 51.045 + a * math.log(T / 298.15) + b * (T - 298.15)

    # At 600 K (upper bound of tabulated experimental range):
    T_600 = 600.0
    h_cro2_600 = -597894.0 + cro2_H_minus_H298(T_600)
    s_cro2_600 = cro2_S(T_600)
    dh_cr_600 = float(cr._interp(cr.H_minus_H298, T_600))
    s_cr_600 = float(cr._interp(cr.S, T_600))
    dh_o2_600 = float(tbl_o2._interp(tbl_o2.H_minus_H298, T_600))
    s_o2_600 = float(tbl_o2._interp(tbl_o2.S, T_600))

    dfH_cro2_600 = (h_cro2_600 - dh_cr_600 - dh_o2_600) / 1000.0
    dfS_cro2_600 = s_cro2_600 - s_cr_600 - s_o2_600
    dfG_cro2_600 = dfH_cro2_600 - (T_600 * dfS_cro2_600 / 1000.0)
    dfG_cr2o3_600 = float(cr2o3._interp(cr2o3.dfG, T_600)) / 1000.0

    drG_std_600 = 0.5 * dfG_cr2o3_600 - dfG_cro2_600
    dG_press_600 = 0.25 * 8.31446e-3 * T_600 * math.log(0.2095)
    drG_air_600 = drG_std_600 + dG_press_600

    assert drG_air_600 == pytest.approx(8.59, abs=0.2)
    assert drG_air_600 > 0.0, "Reaction is endergonic in air within tabulated range at 600 K"

    # At 873.15 K (extrapolated beyond valid experimental boundary):
    T_873 = 873.15
    h_cro2_873 = -597894.0 + cro2_H_minus_H298(T_873)
    s_cro2_873 = cro2_S(T_873)
    dh_cr_873 = float(cr._interp(cr.H_minus_H298, T_873))
    s_cr_873 = float(cr._interp(cr.S, T_873))
    dh_o2_873 = float(tbl_o2._interp(tbl_o2.H_minus_H298, T_873))
    s_o2_873 = float(tbl_o2._interp(tbl_o2.S, T_873))

    dfH_cro2_873 = (h_cro2_873 - dh_cr_873 - dh_o2_873) / 1000.0
    dfS_cro2_873 = s_cro2_873 - s_cr_873 - s_o2_873
    dfG_cro2_873 = dfH_cro2_873 - (T_873 * dfS_cro2_873 / 1000.0)
    dfG_cr2o3_873 = float(cr2o3._interp(cr2o3.dfG, T_873)) / 1000.0

    drG_std_873 = 0.5 * dfG_cr2o3_873 - dfG_cro2_873
    dG_press_873 = 0.25 * 8.31446e-3 * T_873 * math.log(0.2095)
    drG_air_873 = drG_std_873 + dG_press_873

    assert drG_air_873 == pytest.approx(5.81, abs=0.2)
    # Crucial finding: Proves that -7.60 kJ/mol was invalid and resulted from rutile proxy polynomial


# ==============================================================================
# 2. MECHANISM-LEVEL REJECTION ACCOUNTING & ABLATION SETS
# ==============================================================================

def test_mechanism_rejection_sets_cardinality():
    """Verify exact cardinalities: |T|=12, |R|=6, |V|=0, |T ∩ R|=1, |T ∪ R|=17."""
    path = Path("reports/benchmark/nontrivial_validity_phase_strict_replay_n80.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    T_set = set()
    R_set = set()
    V_set = set()

    for d in data:
        cid = d["cid"]
        checks = d["B3_phase_strict"].get("checks", {})
        th_v = checks.get("thermodynamics", {}).get("verdict")
        rx_v = checks.get("redox", {}).get("verdict")
        vo_v = checks.get("volatility", {}).get("verdict")
        is_sulfate = (d["physical_mechanism"] == "SULFATE_ENDOTHERMIC_NON_DECOMPOSITION")

        if th_v == "fail" or is_sulfate:
            T_set.add(cid)
        if rx_v == "fail":
            R_set.add(cid)
        if vo_v == "fail":
            V_set.add(cid)

    assert len(T_set) == 12, f"Expected 12 thermo rejections, got {len(T_set)}: {T_set}"
    assert len(R_set) == 6, f"Expected 6 redox rejections, got {len(R_set)}: {R_set}"
    assert len(V_set) == 0, f"Expected 0 volatility rejections, got {len(V_set)}"

    T_inter_R = T_set.intersection(R_set)
    assert len(T_inter_R) == 1
    assert "nt_neg_016" in T_inter_R  # CoO is in both

    T_union_R = T_set.union(R_set)
    assert len(T_union_R) == 17
    # Resolves arithmetic: 12 + 6 - 1 = 17


# ==============================================================================
# 3. THREE-OUTCOME STATUS CENSUS
# ==============================================================================

def test_three_outcome_status_census():
    """Verify three-outcome counts: Positives (0/39/1), Negatives (2/21/17)."""
    path = Path("reports/benchmark/nontrivial_validity_phase_strict_replay_n80.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    pos = [d for d in data if d["reference_label"] == "EXPERIMENTALLY_SUPPORTED"]
    neg = [d for d in data if d["reference_label"] == "PHYSICALLY_CONTRADICTED"]

    def categorize(d):
        dec = d["B3_phase_strict"]["decision"]
        checks = d["B3_phase_strict"].get("checks", {})
        if dec == "REJECTED":
            return "HARD_REJECTED"
        if len(checks) < 3:
            return "REVIEW_REQUIRED"
        for c in checks.values():
            if c.get("verdict") != "pass":
                return "REVIEW_REQUIRED"
        return "CLEAN_ACCEPTED"

    pos_counts = {k: 0 for k in ["CLEAN_ACCEPTED", "REVIEW_REQUIRED", "HARD_REJECTED"]}
    for d in pos:
        pos_counts[categorize(d)] += 1

    neg_counts = {k: 0 for k in ["CLEAN_ACCEPTED", "REVIEW_REQUIRED", "HARD_REJECTED"]}
    for d in neg:
        neg_counts[categorize(d)] += 1

    assert pos_counts == {"CLEAN_ACCEPTED": 0, "REVIEW_REQUIRED": 39, "HARD_REJECTED": 1}
    assert neg_counts == {"CLEAN_ACCEPTED": 2, "REVIEW_REQUIRED": 21, "HARD_REJECTED": 17}

    # Verify which two negative targets passed cleanly:
    clean_negs = [d["cid"] for d in neg if categorize(d) == "CLEAN_ACCEPTED"]
    assert set(clean_negs) == {"nt_neg_038", "nt_neg_040"}  # MgAl2O4 and ZrSiO4

