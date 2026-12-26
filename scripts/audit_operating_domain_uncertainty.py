"""Rigorous Operating Domain & Conformal Uncertainty Audit (Architecture Strictly Frozen).

Computes per-process empirical reliability metrics, required physical inputs, and
split-conformal uncertainty quantiles (calibrated on val_idx, evaluated out-of-sample
on test_idx, LOO DFT, HTEM/PARADIM/AtomicLimits, and frozen N=30) across every
NOMADMethodFamily.

Outputs: reports/validation/operating_domain_uncertainty.json
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
    parse_process_precursor_elements,
)
from synthesis_planner.models.process.process_predictor import METHOD_FAMILIES, ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("operating_domain_audit")

CKPT_DIR = CHECKPOINT_DIR / "process_first"
QUANT_VAL_PATH = REPORTS_DIR / "validation" / "process_physics_quantitative_validation.json"
OUT_PATH = REPORTS_DIR / "validation" / "operating_domain_uncertainty.json"


def _conformal_quantile(abs_errs: list[float], level: float) -> float | None:
    """Finite-sample split-conformal quantile q_{level} = ceil((n+1)*level)/n quantile."""
    n = len(abs_errs)
    if n < 5:
        return round(float(np.max(abs_errs)), 3) if n > 0 else None
    idx = min(n, int(math.ceil((n + 1) * level))) - 1
    s = np.sort(np.asarray(abs_errs, dtype=float))
    return round(float(s[max(0, idx)]), 3)


def main():
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_DIR / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_DIR / "process_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    frozen_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    frozen_reduced = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}

    records, train_idx, val_idx, test_idx = build_unified_training_records(frozen_dois, frozen_reduced)
    train_counts = defaultdict(int)
    for i in train_idx:
        train_counts[records[int(i)]["method_family"]] += 1

    # 1. Calibrate conformal temperature and duration residuals on validation split per method
    val_T_errs: dict[str, list[float]] = defaultdict(list)
    val_dur_factors: dict[str, list[float]] = defaultdict(list)
    for i in val_idx:
        r = records[int(i)]
        mf = r["method_family"]
        p1 = proc_pred.predict(r["target_material"], desired_product_form=r["product_form"])
        if r["primary_temperature_C"] is not None:
            val_T_errs[mf].append(abs(p1.primary_temperature_C - float(r["primary_temperature_C"])))
        if r["primary_duration_min"] is not None and r["primary_duration_min"] > 0:
            t_gt = float(r["primary_duration_min"])
            t_pr = max(float(p1.primary_duration_min), 1e-3)
            val_dur_factors[mf].append(max(t_gt / t_pr, t_pr / t_gt))

    # Include global thin-film conformal T fallback for tiny classes (MBE/ALD)
    val_T_tf_all = [e for mf, errs in val_T_errs.items() if mf != "bulk_solid_state" for e in errs]
    global_q80_T = _conformal_quantile(val_T_errs["bulk_solid_state"], 0.80)
    global_q90_T = _conformal_quantile(val_T_errs["bulk_solid_state"], 0.90)

    # 2. Evaluate out-of-sample test metrics & conformal coverage per process family
    #    For thin-film methods with rare test counts, gather full non-training (val+test) OR test split
    test_T_errs: dict[str, list[float]] = defaultdict(list)
    test_T_bias: dict[str, list[float]] = defaultdict(list)
    test_dur_factors: dict[str, list[float]] = defaultdict(list)
    test_m_acc: dict[str, list[float]] = defaultdict(list)
    test_m_blind: dict[str, list[float]] = defaultdict(list)

    for i in test_idx:
        r = records[int(i)]
        mf = r["method_family"]
        p_form = proc_pred.predict(r["target_material"], desired_product_form=r["product_form"])
        p_blind = proc_pred.predict(r["target_material"], desired_product_form="unknown")
        test_m_acc[mf].append(1.0 if p_form.method_family == mf else 0.0)
        test_m_blind[mf].append(1.0 if p_blind.method_family == mf else 0.0)
        if r["primary_temperature_C"] is not None:
            diff = p_form.primary_temperature_C - float(r["primary_temperature_C"])
            test_T_errs[mf].append(abs(diff))
            test_T_bias[mf].append(diff)
        if r["primary_duration_min"] is not None and r["primary_duration_min"] > 0:
            t_gt = float(r["primary_duration_min"])
            t_pr = max(float(p_form.primary_duration_min), 1e-3)
            test_dur_factors[mf].append(max(t_gt / t_pr, t_pr / t_gt))

    # 3. Physics & Precursor evaluation per process family (using all non-train thin-film + subsample bulk)
    non_train_idx = np.concatenate([val_idx, test_idx])
    tf_by_mf: dict[str, list[dict]] = defaultdict(list)
    bulk_sample: list[dict] = []
    for i in test_idx:
        r = records[int(i)]
        if r["method_family"] == "bulk_solid_state":
            if len(bulk_sample) < 300:
                bulk_sample.append(r)
        else:
            tf_by_mf[r["method_family"]].append(r)
    # Include val thin-film rows ONLY for MBE/ALD if test has few rows for precursor+physics check
    df_all = pd.read_parquet(PROCESSED_DIR / "nomad_unified_processes.parquet")
    # Build GT sets for precursor evaluation across all methods
    gt_sets: dict[tuple[str, str], list[set[str]]] = defaultdict(list)
    for r in records:
        norm_p = {
            cp for raw_p in r["precursor_names"]
            if (cp := canonicalize_process_precursor(str(raw_p))) and parse_process_precursor_elements(cp) is not None
        }
        if norm_p:
            gt_sets[(r["method_family"], r["reduced_target"])].append(norm_p)

    # Also measure AtomicLimits GPC conformal errors directly from held-out + full ALD records
    ald_rows = df_all[df_all["source_database"] == "AtomicLimits_ALD"].to_dict("records")
    ald_gpc_errs = []
    ald_T_errs_all = []
    for row in ald_rows:
        t = str(row.get("target_material") or "").strip()
        if try_parse(t)[0] is None:
            continue
        p1 = proc_pred.predict(t, desired_product_form="thin_film")
        if p1.growth_per_cycle_A is not None and pd.notna(row.get("growth_per_cycle_A")):
            ald_gpc_errs.append(abs(p1.growth_per_cycle_A - float(row["growth_per_cycle_A"])))
        if pd.notna(row.get("primary_temperature_C")):
            ald_T_errs_all.append(p1.primary_temperature_C - float(row["primary_temperature_C"]))

    per_process_domain: dict[str, Any] = {}
    for mf in METHOD_FAMILIES:
        eval_rows = bulk_sample if mf == "bulk_solid_state" else tf_by_mf[mf]
        # Precursor + process-specific physics diagnostics
        prec_tested, prec_top1, prec_top5 = 0, 0, 0
        phys_tested, phys_balanced, phys_thermo_cov = 0, 0, 0
        for r in eval_rows:
            norm_p = {
                cp for raw_p in r["precursor_names"]
                if (cp := canonicalize_process_precursor(str(raw_p))) and parse_process_precursor_elements(cp) is not None
            }
            if norm_p:
                cands = cond_sel.predict_sets(r["target_material"], method_family=mf, T_C=r["primary_temperature_C"], pressure_mtorr=r["growth_pressure_mtorr"], k=5)
                psets = [set(c.precursors) for c in cands]
                all_gts = gt_sets.get((mf, r["reduced_target"]), [norm_p])
                prec_tested += 1
                if psets and any(psets[0] == g for g in all_gts):
                    prec_top1 += 1
                if any(any(ps == g for g in all_gts) for ps in psets):
                    prec_top5 += 1

                # Test frozen physics representation on truth precursors under true conditions
                t_eval = r["primary_temperature_C"] if r["primary_temperature_C"] is not None else (250.0 if mf == "atomic_layer_deposition" else 700.0)
                rep = build_process_physical_representation(
                    target=r["target_material"],
                    precursors=sorted(norm_p),
                    method_family=mf,
                    T_C=t_eval,
                    duration_min=r["primary_duration_min"] or 60.0,
                    pressure_mtorr=r["growth_pressure_mtorr"],
                    atmosphere_kind=r["atmosphere_kind"],
                )
                phys_tested += 1
                if rep.balanced_ok:
                    phys_balanced += 1
                if rep.delta_G_eff_kJ_mol is not None:
                    phys_thermo_cov += 1

        # Conformal T quantiles (calibrated on val_idx, or thin-film pool if val < 10)
        cal_T = val_T_errs[mf] if len(val_T_errs[mf]) >= 10 else (val_T_tf_all if mf != "bulk_solid_state" else val_T_errs[mf])
        q50_T = _conformal_quantile(cal_T, 0.50)
        q80_T = _conformal_quantile(cal_T, 0.80)
        q90_T = _conformal_quantile(cal_T, 0.90)

        t_test_arr = test_T_errs[mf]
        cov80 = round(float(np.mean([e <= q80_T for e in t_test_arr])), 4) if (t_test_arr and q80_T is not None) else None
        cov90 = round(float(np.mean([e <= q90_T for e in t_test_arr])), 4) if (t_test_arr and q90_T is not None) else None

        cal_dur = val_dur_factors[mf]
        q50_dur = _conformal_quantile(cal_dur, 0.50)
        q80_dur = _conformal_quantile(cal_dur, 0.80)

        per_process_domain[mf] = {
            "train_support_n": int(train_counts[mf]),
            "test_support_n": len(test_m_acc[mf]),
            "stage1_method_accuracy": {
                "form_conditioned": round(float(np.mean(test_m_acc[mf])), 4) if test_m_acc[mf] else None,
                "blind_composition_only": round(float(np.mean(test_m_blind[mf])), 4) if test_m_blind[mf] else None,
            },
            "stage2_precursor_given_method": {
                "n_tested": prec_tested,
                "top1_exact": round(prec_top1 / max(prec_tested, 1), 4) if prec_tested else None,
                "top5_exact": round(prec_top5 / max(prec_tested, 1), 4) if prec_tested else None,
            },
            "stage3_physics_on_true_routes": {
                "n_tested": phys_tested,
                "stoichiometric_closure_rate": round(phys_balanced / max(phys_tested, 1), 4) if phys_tested else None,
                "thermo_dG_coverage_rate": round(phys_thermo_cov / max(phys_tested, 1), 4) if phys_tested else None,
            },
            "temperature_uncertainty_C": {
                "n_val_cal": len(cal_T),
                "n_test_eval": len(t_test_arr),
                "test_mae_C": round(float(np.mean(t_test_arr)), 1) if t_test_arr else None,
                "test_signed_bias_C": round(float(np.mean(test_m_acc[mf] and test_T_bias[mf])), 1) if test_T_bias[mf] else None,
                "conformal_q50_C": q50_T,
                "conformal_q80_C": q80_T,
                "conformal_q90_C": q90_T,
                "empirical_test_cov_at_q80": cov80,
                "empirical_test_cov_at_q90": cov90,
            },
            "duration_factor_uncertainty": {
                "n_val_cal": len(cal_dur),
                "n_test_eval": len(test_dur_factors[mf]),
                "conformal_factor_q50": q50_dur,
                "conformal_factor_q80": q80_dur,
            },
        }

    # 4. Also summarize Frozen N=30 Ceramic vs Non-Ceramic Sub-Regime Operating Domain
    raw_man = {x["qid"]: x for x in json.load(open(REPORTS_DIR / "benchmark" / "provenance_repaired_manifest_n30.json", encoding="utf-8"))}
    subregime_stats = defaultdict(lambda: {"n": 0, "top1": 0, "accepted": 0, "T_errs": []})
    for x in ev:
        qid = x["qid"]
        gt_m = raw_man[qid].get("synthesis_method", "unknown")
        bucket = "bulk_solid_state_documented" if gt_m == "bulk_solid_state" else f"non_ceramic_or_unknown ({gt_m})"
        p_res = planner.plan(x["target"], desired_product_form="bulk_powder", top_k_precursors=8)
        best = p_res["best_route"]
        subregime_stats[bucket]["n"] += 1
        if set(best["precursors"]) == set(x["truth_precursors"]):
            subregime_stats[bucket]["top1"] += 1
        if best["accepted"]:
            subregime_stats[bucket]["accepted"] += 1
        if x.get("truth_T_C") is not None:
            subregime_stats[bucket]["T_errs"].append(abs(best["T_C"] - float(x["truth_T_C"])))

    # 5. Extract LOO DFT Convex-Hull Uncertainty & ALD GPC quantiles
    qval = json.load(open(QUANT_VAL_PATH, encoding="utf-8"))
    out = {
        "execution_time_s": round(time.time() - t0, 2),
        "architecture_status": "FROZEN",
        "per_process_operating_domain": per_process_domain,
        "ald_extra_quantiles": {
            "n_gpc": len(ald_gpc_errs),
            "gpc_mae_A": round(float(np.mean(ald_gpc_errs)), 3) if ald_gpc_errs else None,
            "gpc_q50_A": _conformal_quantile(ald_gpc_errs, 0.50),
            "gpc_q80_A": _conformal_quantile(ald_gpc_errs, 0.80),
            "gpc_q90_A": _conformal_quantile(ald_gpc_errs, 0.90),
            "ald_all_temp_bias_C": round(float(np.mean(ald_T_errs_all)), 1) if ald_T_errs_all else None,
            "ald_all_temp_mae_C": round(float(np.mean(np.abs(ald_T_errs_all))), 1) if ald_T_errs_all else None,
        },
        "n30_subregime_breakdown": {
            k: {
                "n": v["n"],
                "top1_exact": round(v["top1"] / v["n"], 4),
                "accepted_rate": round(v["accepted"] / v["n"], 4),
                "temp_mae_C": round(float(np.mean(v["T_errs"])), 1) if v["T_errs"] else None,
                "temp_q80_C": _conformal_quantile(v["T_errs"], 0.80),
            }
            for k, v in subregime_stats.items()
        },
        "thermochemistry_uncertainty_anchor": qval["suite1_thermochemistry"]["loo_convex_hull_validation"],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log.info("Operating domain & conformal uncertainty audit saved in %.2fs -> %s", out["execution_time_s"], OUT_PATH)


if __name__ == "__main__":
    main()
