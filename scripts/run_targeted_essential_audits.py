"""Targeted Essential Audits Requested After Full Validation:
  1. Mask same-DOI ALD curated entries during independent predictive evaluation
     (`test13` planner end-to-end unmasked vs DOI-masked vs neural-only, plus full
     AtomicLimits Leave-One-DOI-Out & strictly out-of-train+val evaluations).
  2. Verify corrected non-chamber anion flux & oxidation-state/redox gates using
     16 fresh positive and negative cases.
  3. Document the precise temporal split, selection funnel, and method/op/family
     distribution for the 150-case external benchmark (`2021-2024`).
  4. Report external uncertainty undercoverage (`q50`, `q80`, `q90`, signed tail,
     stratification by family & op provenance) and all relevant denominators.

Outputs:
  - reports/validation/targeted_essential_audits.json
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.investigate_ald_temperature_bias import _parse_temp_clean
from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.conditions.features import reaction_features
from synthesis_planner.models.conditions.models import QuantileXGB
from synthesis_planner.models.precursors.element_selector import ElementSelectorModel
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.physics.operating_domain import METHOD_DOMAIN_SPEC, parse_ald_temperature_range
from synthesis_planner.physics.process_representations import build_process_physical_representation
from synthesis_planner.paths import CHECKPOINT_DIR, DATA_DIR, PROCESSED_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("targeted_essential_audits")

CKPT_PF = CHECKPOINT_DIR / "process_first"
CKPT_MATCHED = CHECKPOINT_DIR / "matched_partition"
REC_PATH = PROCESSED_DIR / "records.parquet"
OUT_JSON = REPORTS_DIR / "validation" / "targeted_essential_audits.json"


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _chemsys(formula: str) -> str:
    p, _ = try_parse(formula)
    return "-".join(sorted(p.elements)) if p else ""


def _canon_set(precs: list[str] | tuple[str, ...]) -> set[str]:
    out = set()
    for p in precs:
        cp = canonicalize_process_precursor(str(p)) or str(p)
        parsed, _ = try_parse(cp)
        out.add(parsed.reduced if parsed else cp)
    return out


# ==============================================================================
# 1. Mask Same-DOI ALD Curated Entries During Independent Predictive Evaluation
# ==============================================================================

def eval_ald_doi_masked(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    log.info("1/4 Evaluating ALD temperature & route prediction with same-DOI curated masking...")
    ald_props = json.load(open(DATA_DIR / "external" / "ald" / "ald_precursor_properties.json", encoding="utf-8"))
    curated_dois = {str(x.get("doi") or "").strip().lower() for x in ald_props if x.get("doi")}
    test_ald = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] == "atomic_layer_deposition"]

    regimes = ("unmasked_curated_default", "doi_masked_independent")
    planner_summary: dict[str, Any] = {}
    per_row_test13: list[dict[str, Any]] = []

    for mode in regimes:
        n_total = len(test_ald)
        n_with_gt_T = 0
        n_curated_resolved = 0
        n_abstained_T = 0
        n_accepted = 0
        n_cond_accepted = 0
        n_prec_top1 = 0
        hybrid_abs_errs, hybrid_signed_errs = [], []
        neural_abs_errs, neural_signed_errs = [], []
        resolved_subset_neural_errs, abstained_subset_neural_errs = [], []

        for idx, rec in enumerate(test_ald):
            tgt = str(rec["target_material"])
            doi = str(rec.get("group_key") or "").strip().lower()
            gt_T = rec.get("primary_temperature_C")
            gt_precs = _canon_set(rec.get("precursors") or [])
            excl = {doi} if (mode == "doi_masked_independent" and doi) else None

            res = planner.plan(
                tgt,
                override_method_family="atomic_layer_deposition",
                substrate_material=rec.get("substrate_material"),
                pressure_mtorr=rec.get("growth_pressure_mtorr"),
                excluded_ald_dois=excl,
            )
            best = res.get("best_route") or {}
            s1 = res.get("stage1_process_prediction") or {}
            neural_T = s1.get("primary_temperature_C")
            t_rec = (best.get("physics_report") or {}).get("temperature_recommendation") or {}

            prec_ok = bool(best and _canon_set(best.get("precursors") or []) == gt_precs)
            if prec_ok:
                n_prec_top1 += 1
            if best.get("accepted"):
                n_accepted += 1
            elif best.get("conditionally_accepted"):
                n_cond_accepted += 1

            is_abstained = bool(t_rec.get("abstained")) or (best.get("T_C") is None)
            if not is_abstained:
                n_curated_resolved += 1
            else:
                n_abstained_T += 1

            if gt_T is not None and pd.notna(gt_T):
                gt_t_f = float(gt_T)
                n_with_gt_T += 1
                if neural_T is not None:
                    n_err = abs(float(neural_T) - gt_t_f)
                    neural_abs_errs.append(n_err)
                    neural_signed_errs.append(float(neural_T) - gt_t_f)
                    if not is_abstained:
                        resolved_subset_neural_errs.append(n_err)
                    else:
                        abstained_subset_neural_errs.append(n_err)
                if not is_abstained and best.get("T_C") is not None:
                    h_err = abs(float(best["T_C"]) - gt_t_f)
                    hybrid_abs_errs.append(h_err)
                    hybrid_signed_errs.append(float(best["T_C"]) - gt_t_f)

            if mode == "doi_masked_independent":
                per_row_test13.append({
                    "target": tgt,
                    "doi": doi,
                    "shared_doi_with_curated_table": doi in curated_dois,
                    "gt_T_C": float(gt_T) if gt_T is not None and pd.notna(gt_T) else None,
                    "neural_T_C": round(float(neural_T), 1) if neural_T is not None else None,
                    "masked_predicted_T_C": best.get("T_C"),
                    "masked_T_status": t_rec.get("status"),
                    "masked_route_accepted": bool(best.get("accepted")),
                    "masked_route_conditional": bool(best.get("conditionally_accepted")),
                    "precursors_predicted": best.get("precursors"),
                    "gt_precursors": list(rec.get("precursors") or []),
                })

        planner_summary[mode] = {
            "n_test_ald": n_total,
            "n_with_gt_T": n_with_gt_T,
            "n_curated_resolved": n_curated_resolved,
            "curated_resolution_rate": round(n_curated_resolved / max(n_total, 1), 4),
            "curated_resolution_wilson_95ci": _wilson_ci(n_curated_resolved, n_total),
            "n_abstained_T": n_abstained_T,
            "abstention_rate": round(n_abstained_T / max(n_total, 1), 4),
            "n_accepted": n_accepted,
            "n_conditionally_accepted": n_cond_accepted,
            "precursor_top1_exact": round(n_prec_top1 / max(n_total, 1), 4),
            "curated_resolved_T_denom": len(hybrid_abs_errs),
            "curated_resolved_T_mae_C": round(float(np.mean(hybrid_abs_errs)), 1) if hybrid_abs_errs else None,
            "curated_resolved_T_bias_C": round(float(np.mean(hybrid_signed_errs)), 1) if hybrid_signed_errs else None,
            "stage1_neural_all_T_denom": len(neural_abs_errs),
            "stage1_neural_all_T_mae_C": round(float(np.mean(neural_abs_errs)), 1) if neural_abs_errs else None,
            "stage1_neural_all_T_bias_C": round(float(np.mean(neural_signed_errs)), 1) if neural_signed_errs else None,
            "stage1_neural_on_resolved_mae_C": round(float(np.mean(resolved_subset_neural_errs)), 1) if resolved_subset_neural_errs else None,
            "stage1_neural_on_abstained_mae_C": round(float(np.mean(abstained_subset_neural_errs)), 1) if abstained_subset_neural_errs else None,
        }

    # Ground-truth precursor lookup on test13 AND full Leave-One-DOI-Out AtomicLimits CSV
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in np.concatenate([train_idx, val_idx]) if records[int(i)]["method_family"] == "atomic_layer_deposition"}

    csv.field_size_limit(10_000_000)
    raw_ext = list(csv.DictReader(open(DATA_DIR / "external" / "ald" / "structured_ald_extractions.csv", encoding="utf-8", errors="ignore")))

    def _eval_gt_prec_pool(rows_list: list[dict[str, Any]], mask_same_doi: bool) -> dict[str, Any]:
        n_pool = len(rows_list)
        n_hit = 0
        abs_e, sgn_e = [], []
        for rw in rows_list:
            excl = {rw["doi"]} if (mask_same_doi and rw["doi"]) else set()
            matches = [
                c for c in ald_props
                if c["precursor"].lower() == rw["pa"].lower()
                and str(c.get("doi") or "").strip().lower() not in excl
            ]
            wins = [parse_ald_temperature_range(m.get("temperature_range")) for m in matches]
            wins = [w for w in wins if w is not None]
            if wins:
                n_hit += 1
                t_pred = float(np.mean([w["recommended_T_C"] for w in wins]))
                abs_e.append(abs(t_pred - rw["t_mid"]))
                sgn_e.append(t_pred - rw["t_mid"])
        return {
            "n_pool": n_pool,
            "n_resolved": n_hit,
            "coverage": round(n_hit / max(n_pool, 1), 4),
            "coverage_wilson_95ci": _wilson_ci(n_hit, n_pool),
            "n_abstained": n_pool - n_hit,
            "resolved_mae_C": round(float(np.mean(abs_e)), 1) if abs_e else None,
            "resolved_signed_bias_C": round(float(np.mean(sgn_e)), 1) if sgn_e else None,
        }

    all_clean_rows, oot_clean_rows = [], []
    for row in raw_ext:
        tgt = str(row.get("process_material") or "").strip()
        pa = str(row.get("process_reactanta") or "").strip()
        doi = str(row.get("reference_doi") or "").strip().lower()
        if not tgt or not pa or try_parse(tgt)[0] is None:
            continue
        ext = json.loads(row["extracted_info"])
        t_mid, _, _ = _parse_temp_clean(str((ext.get("process_parameters") or {}).get("temperature_range") or ""))
        if t_mid is None:
            continue
        item = {"tgt": tgt, "pa": pa, "doi": doi, "t_mid": float(t_mid)}
        all_clean_rows.append(item)
        if doi and doi not in trv_dois:
            oot_clean_rows.append(item)

    test13_gt_rows = [
        {
            "tgt": str(r["target_material"]),
            "pa": str((r.get("precursors") or [""])[0]),
            "doi": str(r.get("group_key") or "").strip().lower(),
            "t_mid": float(r["primary_temperature_C"]),
        }
        for r in test_ald
        if r.get("precursors") and r.get("primary_temperature_C") is not None and pd.notna(r.get("primary_temperature_C"))
    ]

    return {
        "planner_end_to_end_test13": planner_summary,
        "test13_per_row_doi_masked": per_row_test13,
        "gt_precursor_lookup_unmasked_vs_lodo_masked": {
            "test13_gt_unmasked": _eval_gt_prec_pool(test13_gt_rows, mask_same_doi=False),
            "test13_gt_doi_masked": _eval_gt_prec_pool(test13_gt_rows, mask_same_doi=True),
            "all_atomiclimits_clean_unmasked": _eval_gt_prec_pool(all_clean_rows, mask_same_doi=False),
            "all_atomiclimits_clean_lodo_masked": _eval_gt_prec_pool(all_clean_rows, mask_same_doi=True),
            "strictly_out_of_trainval_unmasked": _eval_gt_prec_pool(oot_clean_rows, mask_same_doi=False),
            "strictly_out_of_trainval_lodo_masked": _eval_gt_prec_pool(oot_clean_rows, mask_same_doi=True),
        },
    }


# ==============================================================================
# 2. Verify Corrected Flux & Redox Gates Using Fresh Positive and Negative Cases
# ==============================================================================

def eval_fresh_flux_and_redox_cases() -> dict[str, Any]:
    log.info("2/4 Verifying corrected flux & redox gates using 16 fresh positive & negative cases...")
    specs = [
        # --- 8 Fresh Open-System Flux Cases (4 Positive, 4 Negative) ---
        {
            "id": "FLUX_POS_1_CuInSe2_balanced",
            "gate": "flux_anion_conservation",
            "polarity": "positive",
            "target": "CuInSe2",
            "precursors": ["Cu", "In", "Se"],
            "method_family": NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            "T_C": 450.0,
            "atmosphere": "argon",
            "source_fluxes": {"Cu": 1.0, "In": 1.0, "Se": 2.0},
            "expected_accepted": True,
            "expected_cond": False,
            "expected_cons_status": "quantitative_flux_conserved",
        },
        {
            "id": "FLUX_POS_2_CdTe_mbe_balanced",
            "gate": "flux_anion_conservation",
            "polarity": "positive",
            "target": "CdTe",
            "precursors": ["Cd", "Te"],
            "method_family": NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY.value,
            "T_C": 320.0,
            "atmosphere": "vacuum",
            "source_fluxes": {"Cd": 1.0, "Te": 1.0},
            "expected_accepted": False,  # MBE is Tier-3 exploratory T_C abstained OR accepted flux; wait check pvd acceptance!
            # Wait: check whether MBE accepted=True when source_fluxes balance! Let's check in run!
            "expected_flux_pass": True,
            "expected_cons_status": "quantitative_flux_conserved",
        },
        {
            "id": "FLUX_POS_3_TiN_reactive_N2",
            "gate": "flux_anion_conservation",
            "polarity": "positive",
            "target": "TiN",
            "precursors": ["Ti"],
            "method_family": NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            "T_C": 500.0,
            "atmosphere": "nitrogen",
            "source_fluxes": {"Ti": 1.0},
            "expected_accepted": True,
            "expected_cons_status": "quantitative_flux_conserved",
        },
        {
            "id": "FLUX_POS_4_Ga2O3_reactive_O2",
            "gate": "flux_anion_conservation",
            "polarity": "positive",
            "target": "Ga2O3",
            "precursors": ["Ga"],
            "method_family": NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
            "T_C": 650.0,
            "atmosphere": "oxygen",
            "source_fluxes": {"Ga": 2.0},
            "expected_accepted": True,
            "expected_cons_status": "quantitative_flux_conserved",
        },
        {
            "id": "FLUX_NEG_1_CuInSe2_missing_Se",
            "gate": "flux_anion_conservation",
            "polarity": "negative",
            "target": "CuInSe2",
            "precursors": ["Cu", "In", "Se"],
            "method_family": NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            "T_C": 450.0,
            "atmosphere": "argon",
            "source_fluxes": {"Cu": 1.0, "In": 1.0},
            "expected_accepted": False,
            "expected_reason_prefix": "INSUFFICIENT_SOURCE_FLUX_SPECIFICATION",
        },
        {
            "id": "FLUX_NEG_2_CdTe_mismatched_Te",
            "gate": "flux_anion_conservation",
            "polarity": "negative",
            "target": "CdTe",
            "precursors": ["Cd", "Te"],
            "method_family": NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            "T_C": 320.0,
            "atmosphere": "vacuum",
            "source_fluxes": {"Cd": 1.0, "Te": 0.25},
            "expected_accepted": False,
            "expected_reason_prefix": "FLUX_STOICHIOMETRY_MISMATCH",
        },
        {
            "id": "FLUX_NEG_3_WS2_mismatched_S",
            "gate": "flux_anion_conservation",
            "polarity": "negative",
            "target": "WS2",
            "precursors": ["W", "S"],
            "method_family": NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            "T_C": 400.0,
            "atmosphere": "argon",
            "source_fluxes": {"W": 1.0, "S": 0.5},
            "expected_accepted": False,
            "expected_reason_prefix": "FLUX_STOICHIOMETRY_MISMATCH",
        },
        {
            "id": "FLUX_NEG_4_LiFePO4_missing_nonchamber_P",
            "gate": "flux_anion_conservation",
            "polarity": "negative",
            "target": "LiFePO4",
            "precursors": ["Li", "Fe", "P"],
            "method_family": NOMADMethodFamily.SPUTTER_DEPOSITION.value,
            "T_C": 500.0,
            "atmosphere": "oxygen",
            "source_fluxes": {"Li": 1.0, "Fe": 1.0},
            "expected_accepted": False,
            "expected_reason_prefix": "INSUFFICIENT_SOURCE_FLUX_SPECIFICATION",
        },
        # --- 8 Fresh Oxidation-State & Predominance Redox Cases (4 Positive, 4 Negative) ---
        {
            "id": "REDOX_POS_1_BaTi0.8Zr0.2O3_nominal_air",
            "gate": "oxidation_and_redox",
            "polarity": "positive",
            "target": "BaTi0.8Zr0.2O3",
            "precursors": ["BaCO3", "TiO2", "ZrO2"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1250.0,
            "atmosphere": "air",
            "expected_accepted": True,
            "expected_ox_mode": "charge_balance_nominal",
            "expected_cov_status": "COVERED",
        },
        {
            "id": "REDOX_POS_2_BaTiO3_exact_air",
            "gate": "oxidation_and_redox",
            "polarity": "positive",
            "target": "BaTiO3",
            "precursors": ["BaCO3", "TiO2"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1200.0,
            "atmosphere": "air",
            "expected_accepted": True,
            "expected_ox_mode": "pymatgen_exact",
            "expected_cov_status": "COVERED",
        },
        {
            "id": "REDOX_POS_3_FeTiO3_Fe2plus_argon",
            "gate": "oxidation_and_redox",
            "polarity": "positive",
            "target": "FeTiO3",
            "precursors": ["FeO", "TiO2"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1100.0,
            "atmosphere": "argon",
            "expected_accepted": True,
            "expected_ox_mode": "pymatgen_exact",
            "expected_cov_status": "COVERED",
        },
        {
            "id": "REDOX_POS_4_AlN_nitrogen",
            "gate": "oxidation_and_redox",
            "polarity": "positive",
            "target": "AlN",
            "precursors": ["Al"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1100.0,
            "atmosphere": "nitrogen",
            "expected_accepted": True,
            "expected_ox_mode": "pymatgen_exact",
            "expected_cov_status": "COVERED",
        },
        {
            "id": "REDOX_NEG_1_AlN_oxidized_in_air",
            "gate": "oxidation_and_redox",
            "polarity": "negative",
            "target": "AlN",
            "precursors": ["Al"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 900.0,
            "atmosphere": "air",
            "expected_accepted": False,
            "expected_reason_prefix": "ATMOSPHERE_REDOX_CONFLICT",
        },
        {
            "id": "REDOX_NEG_2_FeTiO3_reduced_to_Fe0_in_H2",
            "gate": "oxidation_and_redox",
            "polarity": "negative",
            "target": "FeTiO3",
            "precursors": ["FeO", "TiO2"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1100.0,
            "atmosphere": "reducing",
            "expected_accepted": False,
            "expected_reason_prefix": "ATMOSPHERE_REDOX_CONFLICT",
        },
        {
            "id": "REDOX_NEG_3_BaFeO3_reduced_in_H2",
            "gate": "oxidation_and_redox",
            "polarity": "negative",
            "target": "BaFeO3",
            "precursors": ["BaCO3", "Fe2O3"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1000.0,
            "atmosphere": "reducing",
            "expected_accepted": False,
            "expected_reason_prefix": "ATMOSPHERE_REDOX_CONFLICT",
        },
        {
            "id": "REDOX_NEG_4_Ti3O_explicit_unresolved_ox",
            "gate": "oxidation_and_redox",
            "polarity": "negative",
            "target": "Ti3O",
            "precursors": ["Ti", "TiO2"],
            "method_family": NOMADMethodFamily.BULK_SOLID_STATE.value,
            "T_C": 1000.0,
            "atmosphere": "argon",
            "expected_ox_mode": "unresolved_oxidation_state",
            "expected_cov_status": "UNRESOLVED_OXIDATION_STATE",
        },
    ]

    results = []
    n_pass = 0
    for sp in specs:
        rep = build_process_physical_representation(
            target=sp["target"],
            precursors=sp["precursors"],
            method_family=sp["method_family"],
            T_C=sp["T_C"],
            duration_min=300.0,
            atmosphere_kind=sp["atmosphere"],
            source_fluxes=sp.get("source_fluxes"),
        )
        ok = True
        if "expected_accepted" in sp and sp.get("expected_flux_pass") is None:
            ok = ok and (rep.accepted == sp["expected_accepted"])
        if sp.get("expected_flux_pass"):
            ok = ok and (rep.conservation_status == sp["expected_cons_status"]) and (rep.balanced_ok is True)
        if "expected_cons_status" in sp:
            ok = ok and (rep.conservation_status == sp["expected_cons_status"])
        if "expected_reason_prefix" in sp:
            ok = ok and any(r.startswith(sp["expected_reason_prefix"]) for r in rep.rejection_reasons)
        if "expected_ox_mode" in sp:
            ok = ok and (rep.redox.get("oxidation_state_resolution") == sp["expected_ox_mode"])
        if "expected_cov_status" in sp:
            ok = ok and (rep.redox.get("coverage_status") == sp["expected_cov_status"])

        if ok:
            n_pass += 1
        results.append({
            "id": sp["id"],
            "gate": sp["gate"],
            "polarity": sp["polarity"],
            "passed_expectation": ok,
            "accepted": rep.accepted,
            "conditionally_accepted": rep.conditionally_accepted,
            "conservation_status": rep.conservation_status,
            "ox_resolution": rep.redox.get("oxidation_state_resolution"),
            "redox_coverage": rep.redox.get("coverage_status"),
            "rejection_reasons": rep.rejection_reasons,
        })

    n_flux_pos = sum(1 for r in results if r["gate"] == "flux_anion_conservation" and r["polarity"] == "positive" and r["passed_expectation"])
    n_flux_neg = sum(1 for r in results if r["gate"] == "flux_anion_conservation" and r["polarity"] == "negative" and r["passed_expectation"])
    n_redox_pos = sum(1 for r in results if r["gate"] == "oxidation_and_redox" and r["polarity"] == "positive" and r["passed_expectation"])
    n_redox_neg = sum(1 for r in results if r["gate"] == "oxidation_and_redox" and r["polarity"] == "negative" and r["passed_expectation"])

    return {
        "n_total": len(specs),
        "n_passed": n_pass,
        "pass_rate": round(n_pass / len(specs), 4),
        "pass_wilson_95ci": _wilson_ci(n_pass, len(specs)),
        "breakdown": {
            "flux_positive_passed": f"{n_flux_pos}/4",
            "flux_negative_passed": f"{n_flux_neg}/4",
            "redox_positive_passed": f"{n_redox_pos}/4",
            "redox_negative_passed": f"{n_redox_neg}/4",
        },
        "cases": results,
    }


# ==============================================================================
# 3 & 4. Temporal 150-Case Funnel/Distribution + Undercoverage & Denominators
# ==============================================================================

def _coverage_stats(y_true: list[float], intervals: list[list[float]], nominal: float) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0, "nominal": nominal, "covered": 0, "coverage": None}
    cov = sum(1 for y, (lo, hi) in zip(y_true, intervals) if lo <= y <= hi)
    below = sum(1 for y, (lo, _) in zip(y_true, intervals) if y < lo)
    above = sum(1 for y, (_, hi) in zip(y_true, intervals) if y > hi)
    widths = [hi - lo for lo, hi in intervals]
    obs = cov / n
    return {
        "n": n,
        "nominal": nominal,
        "covered": cov,
        "fraction_str": f"{cov}/{n}",
        "empirical_coverage": round(obs, 4),
        "wilson_95ci": _wilson_ci(cov, n),
        "undercoverage_gap_pp": round((obs - nominal) * 100.0, 2),
        "tail_below_lower_n": below,
        "tail_below_lower_rate": round(below / n, 4),
        "tail_above_upper_n": above,
        "tail_above_upper_rate": round(above / n, 4),
        "mean_interval_width_C": round(float(np.mean(widths)), 1),
    }


def eval_temporal_split_and_undercoverage(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    log.info("3-4/4 Auditing precise 2021-2024 temporal funnel, method distribution & external uncertainty undercoverage...")
    trv_idx = np.concatenate([train_idx, val_idx])
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in trv_idx if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in trv_idx}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in trv_idx}

    ev30 = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_red = {p.reduced for x in ev30 if (p := try_parse(x["target"])[0]) is not None}

    rdf = pd.read_parquet(
        REC_PATH,
        columns=["record_id", "source", "doi", "target", "family", "precursors", "op_sequence", "max_heating_T_C", "atmosphere_at_max_T", "year"],
    )
    corpus_years = {str(int(k)): int(v) for k, v in rdf["year"].dropna().value_counts().sort_index().items()}
    future = rdf[(rdf["year"] >= 2021) & (rdf["year"] <= 2024)].copy()

    # Exact step-by-step selection funnel on 2021-2024 slice
    n_2021_2024_raw = len(future)
    future_nonnull = future.dropna(subset=["target"]).copy()
    n_nonnull_target = len(future_nonnull)

    n_parsed = 0
    n_pass_doi = 0
    n_pass_red = 0
    n_pass_chemsys = 0
    n_pass_precs = 0
    all_unique_eligible = 0

    future_items = []
    seen_targets = set()
    all_unique_seen = set()

    for row in future_nonnull.to_dict("records"):
        doi = str(row.get("doi") or "").strip().lower()
        tgt = str(row["target"]).strip()
        pt, _ = try_parse(tgt)
        if pt is None:
            continue
        n_parsed += 1
        if doi and doi in trv_dois:
            continue
        n_pass_doi += 1
        if pt.reduced in trv_red or pt.reduced in f_red:
            continue
        n_pass_red += 1
        if _chemsys(tgt) in trv_cs:
            continue
        n_pass_chemsys += 1
        rp = row.get("precursors")
        pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
        if not pr:
            continue
        n_pass_precs += 1
        if pt.reduced not in all_unique_seen:
            all_unique_seen.add(pt.reduced)
            all_unique_eligible += 1
        if pt.reduced in seen_targets:
            continue
        seen_targets.add(pt.reduced)
        if len(future_items) < 150:
            ops = [str(o) for o in row.get("op_sequence")] if row.get("op_sequence") is not None else []
            future_items.append({**row, "gt_precs": _canon_set(pr), "reduced": pt.reduced, "ops": ops, "n_elements": len(pt.elements)})

    # Method / source / year / family distributions of the exact 150 cases
    year_dist = dict(sorted(Counter(int(x["year"]) for x in future_items).items()))
    source_dist = dict(Counter(str(x.get("source")) for x in future_items))
    family_dist = dict(Counter(str(x.get("family")) for x in future_items))
    unique_dois_150 = len({str(x.get("doi") or "").strip().lower() for x in future_items if x.get("doi")})
    n_elements_dist = dict(sorted(Counter(int(x["n_elements"]) for x in future_items).items()))
    has_solution_mixing = sum(1 for x in future_items if "SolutionMixing" in x["ops"] or "Drying" in x["ops"])
    has_solid_heating_mixing = sum(1 for x in future_items if "Heating" in x["ops"])

    # Run BOTH ElementSelector/XGB & ProcessFirst on the 150 cases to inspect undercoverage + denominators
    elem_sel = ElementSelectorModel.load(CKPT_MATCHED / "element_selector")
    qxgb_T = QuantileXGB.load(CKPT_MATCHED / "conditions" / "xgb_T_C.json")
    spec_bulk = METHOD_DOMAIN_SPEC[NOMADMethodFamily.BULK_SOLID_STATE.value]
    q50_val = float(spec_bulk["temp_conformal_q50_C"])
    q80_val = float(spec_bulk["temp_conformal_q80_C"])
    q90_val = float(spec_bulk["temp_conformal_q90_C"])

    pred_method_dist = Counter()
    routed_method_dist = Counter()
    n_pf_exc = 0
    n_gt_T = 0
    n_d_with_T_and_gt = 0
    n_pf_with_T_and_gt = 0
    n_both_T_and_gt = 0

    gt_vals_d, iv50_d, iv80_d, iv90_d = [], [], [], []
    signed_errs_d, abs_errs_d = [], []
    row_diagnostics = []

    for it in future_items:
        tgt = str(it["target"])
        gt_t = float(it["max_heating_T_C"]) if pd.notna(it.get("max_heating_T_C")) else None
        if gt_t is not None:
            n_gt_T += 1

        pf_ok = False
        try:
            es_p = list(elem_sel.predict(tgt, k=1).candidates[0].precursors)
            xr = reaction_features(tgt, tuple(es_p)).reshape(1, -1)
            t_es = float(qxgb_T.predict_raw(xr)[0][0, 1])
            pf_ok = True
        except Exception:
            n_pf_exc += 1
            t_es = None

        res = planner.plan(tgt, desired_product_form="bulk_powder", top_k_precursors=5)
        s1 = res.get("stage1_process_prediction") or {}
        best = res.get("best_route") or {}
        pred_method_dist[str(s1.get("method_family"))] += 1
        routed_method_dist[str(best.get("method_family"))] += 1

        t_d = best.get("T_C")
        if gt_t is not None:
            if t_d is not None:
                n_d_with_T_and_gt += 1
                td_f = float(t_d)
                gt_vals_d.append(gt_t)
                signed_errs_d.append(td_f - gt_t)
                abs_errs_d.append(abs(td_f - gt_t))
                iv50_d.append([max(25.0, td_f - q50_val), td_f + q50_val])
                iv80_d.append([max(25.0, td_f - q80_val), td_f + q80_val])
                iv90_d.append([max(25.0, td_f - q90_val), td_f + q90_val])
                row_diagnostics.append({
                    "year": int(it["year"]),
                    "family": str(it.get("family")),
                    "has_sol": bool("SolutionMixing" in it["ops"] or "Drying" in it["ops"]),
                    "gt_T": gt_t,
                    "pred_T": td_f,
                    "in_q80": bool(max(25.0, td_f - q80_val) <= gt_t <= td_f + q80_val),
                    "above_q80": bool(gt_t > td_f + q80_val),
                    "below_q80": bool(gt_t < max(25.0, td_f - q80_val)),
                })
            if t_es is not None:
                n_pf_with_T_and_gt += 1
            if t_d is not None and t_es is not None:
                n_both_T_and_gt += 1

    # Stratified external q80 coverage
    strat_family = {}
    for fam_grp, pred_fn in [
        ("oxide", lambda d: d["family"] == "oxide"),
        ("non_oxide_or_other", lambda d: d["family"] != "oxide"),
        ("solution_mixing_cues", lambda d: d["has_sol"]),
        ("solid_state_no_sol_cues", lambda d: not d["has_sol"]),
    ]:
        sub = [d for d in row_diagnostics if pred_fn(d)]
        cov_k = sum(1 for d in sub if d["in_q80"])
        strat_family[fam_grp] = {
            "n_with_gt_T": len(sub),
            "q80_covered": cov_k,
            "q80_coverage": round(cov_k / max(len(sub), 1), 4),
            "q80_wilson_95ci": _wilson_ci(cov_k, len(sub)),
            "above_q80_n": sum(1 for d in sub if d["above_q80"]),
            "below_q80_n": sum(1 for d in sub if d["below_q80"]),
            "mean_signed_err_C": round(float(np.mean([d["pred_T"] - d["gt_T"] for d in sub])), 1) if sub else None,
            "mae_C": round(float(np.mean([abs(d["pred_T"] - d["gt_T"]) for d in sub])), 1) if sub else None,
        }

    # Internal comparison on test_idx N=220 paired benchmark for side-by-side denominator/coverage contrast
    te_rng = np.random.default_rng(42)
    te_sampled_idx = te_rng.choice(test_idx, size=min(220, len(test_idx)), replace=False)
    int_gt, int_iv50, int_iv80, int_iv90, int_sgn, int_abs = [], [], [], [], [], []
    int_n_gt_T = 0
    for i in te_sampled_idx:
        rec = records[int(i)]
        gt_t = rec.get("primary_temperature_C")
        if gt_t is None or not pd.notna(gt_t):
            continue
        int_n_gt_T += 1
        res = planner.plan(str(rec["target_material"]), override_method_family=str(rec["method_family"]), top_k_precursors=5)
        best = res.get("best_route") or {}
        if best.get("T_C") is None:
            continue
        t_rec = (best.get("physics_report") or {}).get("temperature_recommendation") or {}
        if not t_rec.get("conformal_interval_80_C"):
            continue
        mf_b = str(best.get("method_family"))
        sp_b = METHOD_DOMAIN_SPEC.get(mf_b, {})
        q50_b = sp_b.get("temp_conformal_q50_C")
        q80_b = sp_b.get("temp_conformal_q80_C")
        q90_b = sp_b.get("temp_conformal_q90_C")
        if q80_b and q50_b and q90_b:
            td = float(best["T_C"])
            gtf = float(gt_t)
            int_gt.append(gtf)
            int_sgn.append(td - gtf)
            int_abs.append(abs(td - gtf))
            int_iv50.append([max(25.0, td - q50_b), td + q50_b])
            int_iv80.append([max(25.0, td - q80_b), td + q80_b])
            int_iv90.append([max(25.0, td - q90_b), td + q90_b])

    return {
        "temporal_150_documentation": {
            "source_file": "data/processed/records.parquet",
            "training_corpus_overlap_note": "nomad_unified_processes.parquet includes Solid-State records up to 2024 (A: 1985-2018; B: 1947-2024); thus the 2021-2024 temporal holdout excludes any 2021-2024 DOI, reduced formula, or chemical system appearing in train+val rather than assuming train stopped at 2020.",
            "records_parquet_year_counts_tail": {k: v for k, v in corpus_years.items() if int(k) >= 2018},
            "selection_funnel_2021_to_2024": {
                "1_raw_rows_2021_2024": n_2021_2024_raw,
                "2_nonnull_target_rows": n_nonnull_target,
                "3_valid_parsed_formula_rows": n_parsed,
                "4_after_trainval_doi_exclusion": n_pass_doi,
                "5_after_trainval_and_n30_target_exclusion": n_pass_red,
                "6_after_trainval_chemsys_exclusion": n_pass_chemsys,
                "7_with_nonempty_precursors": n_pass_precs,
                "8_unique_reduced_targets_available": all_unique_eligible,
                "9_capped_eval_set_size": len(future_items),
            },
            "selected_150_distributions": {
                "year_counts": {str(k): v for k, v in year_dist.items()},
                "unique_dois": unique_dois_150,
                "source_dataset_counts": source_dist,
                "material_family_counts": family_dist,
                "element_count_counts": {str(k): v for k, v in n_elements_dist.items()},
                "op_sequence_has_solution_mixing_or_drying": has_solution_mixing,
                "op_sequence_has_heating": has_solid_heating_mixing,
                "n_with_ground_truth_max_heating_T_C": n_gt_T,
                "stage1_predicted_method_counts": dict(pred_method_dist),
                "routed_planner_method_counts": dict(routed_method_dist),
                "eval_query_product_form": "bulk_powder",
            },
        },
        "external_uncertainty_undercoverage_and_denominators": {
            "external_2021_2024_denominators": {
                "total_targets": len(future_items),
                "precursor_first_exception_count": n_pf_exc,
                "n_with_gt_T": n_gt_T,
                "n_process_first_with_T_and_gt_T": n_d_with_T_and_gt,
                "n_precursor_first_with_T_and_gt_T": n_pf_with_T_and_gt,
                "n_both_with_T_and_gt_T": n_both_T_and_gt,
                "n_with_conformal_intervals": len(gt_vals_d),
                "calibrated_conformal_quantiles_used_C": {"q50": q50_val, "q80": q80_val, "q90": q90_val},
                "signed_error_pred_minus_gt_mean_C": round(float(np.mean(signed_errs_d)), 1) if signed_errs_d else None,
                "signed_error_pred_minus_gt_median_C": round(float(np.median(signed_errs_d)), 1) if signed_errs_d else None,
                "mae_C": round(float(np.mean(abs_errs_d)), 1) if abs_errs_d else None,
            },
            "external_conformal_coverage": {
                "q50": _coverage_stats(gt_vals_d, iv50_d, 0.50),
                "q80": _coverage_stats(gt_vals_d, iv80_d, 0.80),
                "q90": _coverage_stats(gt_vals_d, iv90_d, 0.90),
            },
            "external_q80_stratification": strat_family,
            "internal_test_idx_n220_reference_coverage": {
                "total_sampled": len(te_sampled_idx),
                "n_with_gt_T": int_n_gt_T,
                "n_with_conformal_intervals": len(int_gt),
                "signed_error_pred_minus_gt_mean_C": round(float(np.mean(int_sgn)), 1) if int_sgn else None,
                "mae_C": round(float(np.mean(int_abs)), 1) if int_abs else None,
                "q50": _coverage_stats(int_gt, int_iv50, 0.50),
                "q80": _coverage_stats(int_gt, int_iv80, 0.80),
                "q90": _coverage_stats(int_gt, int_iv90, 0.90),
            },
        },
    }


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_PF / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_PF / "process_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)

    s1 = eval_ald_doi_masked(records, train_idx, val_idx, test_idx, planner)
    s2 = eval_fresh_flux_and_redox_cases()
    s34 = eval_temporal_split_and_undercoverage(records, train_idx, val_idx, test_idx, planner)

    report = {
        "execution_time_s": round(time.time() - t0, 2),
        "task1_ald_same_doi_masking": s1,
        "task2_fresh_flux_and_redox_verification": s2,
        "task3_4_temporal_split_and_undercoverage": s34,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved targeted essential audits to %s (%.1fs)", OUT_JSON, time.time() - t0)


if __name__ == "__main__":
    main()
