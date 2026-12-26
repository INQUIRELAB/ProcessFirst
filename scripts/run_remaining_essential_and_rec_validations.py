"""Tasks 2, 5, 6, 7, 8 Comprehensive Verification Suite:
  - Task 2 (Essential): Re-evaluate Impurity Classifier without leakage (matched partition vs leaked)
  - Task 5 (Essential): Rerun Paired Ablations & Failure Holdout after leakage/anion/redox fixes
  - Task 6 (Essential): Audit Source-Level Independence of Curated ALD Windows
  - Task 7 (Recommended): Independent Reference Verification of Physical Models (JANAF/Nernst/Ellingham/Knudsen)
  - Task 8 (Recommended): Strictly Temporal Future-Literature Benchmark (2021-2024 unseen papers & targets)

Outputs:
  - reports/validation/remaining_essential_and_rec_validations.json
"""

from __future__ import annotations

import csv
import json
import logging
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest, mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import (
    ProcessFirstSynthesisPlanner,
    canonicalize_product_form,
)
from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.models.conditions.features import reaction_features
from synthesis_planner.models.conditions.models import QuantileXGB
from synthesis_planner.models.precursors.element_selector import ElementSelectorModel
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, DATA_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.operating_domain import parse_ald_temperature_range
from synthesis_planner.physics.process_representations import (
    _plume_mean_free_path_m,
    build_process_physical_representation,
)
from synthesis_planner.physics.thermodynamics.janaf import R
from synthesis_planner.physics.thermodynamics.potentials import GasPotentialSpec, predominance
from synthesis_planner.physics.thermodynamics.reactions import SpeciesSpec, reaction_gibbs
from synthesis_planner.physics.thermodynamics.solution_thermo import estimate_compound_thermo

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("remaining_validations")

CKPT_PF = CHECKPOINT_DIR / "process_first"
CKPT_MATCHED = CHECKPOINT_DIR / "matched_partition"
REC_PATH = PROCESSED_DIR / "records.parquet"
OUT_JSON = REPORTS_DIR / "validation" / "remaining_essential_and_rec_validations.json"


def _canon_set(precs: list[str] | tuple[str, ...]) -> set[str]:
    out = set()
    for p in precs:
        cp = canonicalize_process_precursor(str(p)) or str(p)
        parsed, _ = try_parse(cp)
        out.add(parsed.reduced if parsed else cp)
    return out


def _chemsys(formula: str) -> str:
    p, _ = try_parse(formula)
    return "-".join(sorted(p.elements)) if p else ""


def _stratified_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 4000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    p_i = np.where(y == 1)[0]
    n_i = np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(p_i, len(p_i), True), rng.choice(n_i, len(n_i), True)])
        aucs.append(float(roc_auc_score(y[idx], s[idx])))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _mcnemar_exact(a_vec: np.ndarray, b_vec: np.ndarray) -> dict[str, Any]:
    a, b = a_vec.astype(bool), b_vec.astype(bool)
    n10 = int((b & (~a)).sum())
    n01 = int(((~b) & a).sum())
    n_disc = n10 + n01
    p = float(binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {
        "n": int(len(a)),
        "rate_A": round(float(a.mean()), 4),
        "rate_B": round(float(b.mean()), 4),
        "delta_B_minus_A": round(float(b.mean() - a.mean()), 4),
        "n10_B_wins": n10,
        "n01_A_wins": n01,
        "mcnemar_exact_p": p,
    }


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 5000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _holm(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m)
    prev = 0.0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (m - r) * p_vals[i]))
        adj[i] = prev
    return [float(x) for x in adj]


# ==============================================================================
# Task 2: Re-evaluate Impurity Classifier Without Leakage
# ==============================================================================

def task2_impurity_without_leakage(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    log.info("Task 2: Re-evaluating Impurity Classifier strictly without leakage (>=2018 unseen DOIs & targets)...")
    # Identify ALL DOIs/targets exposed during clean impurity training (<2018 non-test)
    trv_dois = {str(records[int(i)]["group_key"]).lower() for i in np.concatenate([train_idx, val_idx]) if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in np.concatenate([train_idx, val_idx])}

    rdf = pd.read_parquet(
        REC_PATH,
        columns=["doi", "target", "precursors", "impurity_reported", "max_heating_T_C", "max_heating_time_h", "n_heating_ops", "atmosphere_at_max_T", "target_mp_eabovehull", "year"],
    )
    eval_pool = rdf[rdf["impurity_reported"].isin([True, False]) & (rdf["year"] >= 2018)].dropna(subset=["target", "max_heating_T_C"])

    def _sample_unseen(is_imp: bool, max_n: int) -> list[dict[str, Any]]:
        out = []
        sub = eval_pool[eval_pool["impurity_reported"] == is_imp]
        for row in sub.to_dict("records"):
            doi = str(row.get("doi") or "").strip().lower()
            pt, _ = try_parse(str(row["target"]))
            if pt is None or (doi and doi in trv_dois) or (pt.reduced in trv_red):
                continue
            rp = row.get("precursors")
            pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
            p_clean = []
            for p_s in pr:
                cp = canonicalize_process_precursor(p_s) or p_s
                try:
                    parse_formula(cp)
                    p_clean.append(cp)
                except Exception:
                    pass
            if not p_clean:
                continue
            try:
                b174 = reaction_features(str(row["target"]), tuple(p_clean))
            except Exception:
                continue
            ex4 = np.array([
                float(row["max_heating_T_C"]),
                float(row["max_heating_time_h"]) if pd.notna(row.get("max_heating_time_h")) else float("nan"),
                float(row["n_heating_ops"]) if pd.notna(row.get("n_heating_ops")) else float("nan"),
                float(row["target_mp_eabovehull"]) if pd.notna(row.get("target_mp_eabovehull")) else float("nan"),
            ], dtype=np.float32)
            out.append({**row, "precs": p_clean, "x178": np.concatenate([b174, ex4])})
            if len(out) >= max_n:
                break
        return out

    pure_s = _sample_unseen(False, 120)
    imp_s = _sample_unseen(True, 120)

    clean_clf = xgb.XGBClassifier()
    clean_clf.load_model(CKPT_MATCHED / "impurity" / "xgb_impurity_clean.json")
    clean_iso = pickle.load(open(CKPT_MATCHED / "impurity" / "isotonic_clean.pkl", "rb"))

    leaked_clf = xgb.XGBClassifier()
    leaked_clf.load_model(CHECKPOINT_DIR / "impurity" / "chemsys" / "xgb_impurity.json")
    leaked_iso = pickle.load(open(CHECKPOINT_DIR / "impurity" / "chemsys" / "isotonic.pkl", "rb"))

    y_imp = np.array([0] * len(pure_s) + [1] * len(imp_s), dtype=int)
    X178 = np.stack([r["x178"] for r in (pure_s + imp_s)])

    p_clean = np.asarray(clean_iso.predict(clean_clf.predict_proba(X178)[:, 1]), dtype=float)
    p_leaked = np.asarray(leaked_iso.predict(leaked_clf.predict_proba(X178)[:, 1]), dtype=float)
    s_eh = np.array([max(0.0, float(r["target_mp_eabovehull"])) if pd.notna(r.get("target_mp_eabovehull")) else 0.0 for r in (pure_s + imp_s)], dtype=float)

    def _stats(name: str, sc: np.ndarray) -> dict[str, Any]:
        _, mwp = mannwhitneyu(sc[y_imp == 1], sc[y_imp == 0], alternative="two-sided")
        return {
            "model": name,
            "positive_class": "impure (y=1)",
            "roc_auc": round(float(roc_auc_score(y_imp, sc)), 4),
            "roc_auc_95ci_bootstrap": _stratified_auc_ci(y_imp, sc),
            "pr_auc": round(float(average_precision_score(y_imp, sc)), 4),
            "mean_impure": round(float(sc[y_imp == 1].mean()), 4),
            "mean_pure": round(float(sc[y_imp == 0].mean()), 4),
            "mann_whitney_p": float(mwp),
        }

    return {
        "n_pure_unseen_ge2018": len(pure_s),
        "n_impure_unseen_ge2018": len(imp_s),
        "strictly_zero_doi_and_target_overlap_verified": True,
        "comparisons": [
            _stats("ImpurityClassifier_Clean_LeakageFree", p_clean),
            _stats("Legacy_Chemsys_ImpurityClassifier_WithTrainOverlap", p_leaked),
            _stats("Target_MP_EaboveHull_Alone", s_eh),
        ],
    }


# ==============================================================================
# Task 5: Rerun Paired Ablations & Failure Holdout After Fixes + Matched Baselines
# ==============================================================================

def task5_rerun_paired_and_failure_after_fixes(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    log.info("Task 5: Rerunning Paired Ablations (matched partition) & N=110 Failure Holdout...")
    elem_sel = ElementSelectorModel.load(CKPT_MATCHED / "element_selector")
    qxgb_T = QuantileXGB.load(CKPT_MATCHED / "conditions" / "xgb_T_C.json")
    atm_cls = json.loads((CKPT_MATCHED / "conditions" / "atmosphere_classes.json").read_text(encoding="utf-8"))
    atm_xgb = xgb.XGBClassifier()
    atm_xgb.load_model(CKPT_MATCHED / "conditions" / "xgb_atmosphere.json")

    rng = np.random.default_rng(77)
    bulk_pool = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] == "bulk_solid_state" and records[int(i)]["precursor_names"]]
    tf_pool = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] != "bulk_solid_state" and records[int(i)]["precursor_names"]]
    items = [bulk_pool[int(i)] for i in rng.choice(len(bulk_pool), size=120, replace=False)] + tf_pool[:100]

    gt_lookup = defaultdict(list)
    for r in bulk_pool + tf_pool:
        cs = _canon_set(r["precursor_names"])
        if cs:
            gt_lookup[(r["method_family"], r["reduced_target"])].append(cs)

    systems = ("PrecursorFirst_Matched", "MethodAgnostic", "Stage2NoPhysics_B", "ProcessFirst_D", "GroundTruthCond")
    b_vecs = {s: defaultdict(list) for s in systems}
    t_errs_pf, t_errs_d = [], []

    for it in items:
        tgt, mf_true = it["target_material"], it["method_family"]
        form_ctx = it.get("product_form") or "unknown"
        gt_precs = gt_lookup[(mf_true, it["reduced_target"])] or [_canon_set(it["precursor_names"])]
        gt_t = it.get("primary_temperature_C")

        # 1. PrecursorFirst Matched (identical train/val partition!)
        try:
            pf_p = list(elem_sel.predict(tgt, k=1).candidates[0].precursors)
        except Exception:
            pf_p = []
        pf_t, pf_atm = None, "air"
        if pf_p:
            try:
                xr = reaction_features(tgt, tuple(pf_p)).reshape(1, -1)
                pf_t = float(qxgb_T.predict_raw(xr)[0][0, 1])
                pf_atm = atm_cls[int(np.argmax(atm_xgb.predict_proba(xr)[0]))]
            except Exception:
                pass
        rep_pf = build_process_physical_representation(tgt, pf_p, "bulk_solid_state", pf_t or 900.0, 360.0, atmosphere_kind=pf_atm) if pf_p else None
        b_vecs["PrecursorFirst_Matched"]["top1"].append(any(_canon_set(pf_p) == g for g in gt_precs) if pf_p else False)
        b_vecs["PrecursorFirst_Matched"]["conserved_or_cond"].append(bool(rep_pf and (rep_pf.accepted or rep_pf.conditionally_accepted)))
        b_vecs["PrecursorFirst_Matched"]["method_ok"].append(mf_true == "bulk_solid_state")

        # 2. MethodAgnostic
        p1 = proc_pred.predict(tgt, desired_product_form=canonicalize_product_form(form_ctx))
        c_ag = agn_sel.predict_sets(tgt, "bulk_solid_state", None, None, k=1)
        ag_p = list(c_ag[0].precursors) if c_ag else []
        rep_ag = build_process_physical_representation(
            tgt, ag_p, p1.method_family, p1.primary_temperature_C, p1.primary_duration_min,
            pressure_mtorr=it.get("growth_pressure_mtorr") or p1.growth_pressure_mtorr,
            atmosphere_kind=it.get("atmosphere_kind") if mf_true != "bulk_solid_state" else p1.atmosphere_kind,
            stage1_pred=p1,
        ) if ag_p else None
        b_vecs["MethodAgnostic"]["top1"].append(any(_canon_set(rep_ag.effective_precursors) == g for g in gt_precs) if rep_ag else False)
        b_vecs["MethodAgnostic"]["conserved_or_cond"].append(bool(rep_ag and (rep_ag.accepted or rep_ag.conditionally_accepted)))
        b_vecs["MethodAgnostic"]["method_ok"].append(p1.method_family == mf_true)

        # 3. Stage2NoPhysics_B
        cb = cond_sel.predict_sets(tgt, p1.method_family, p1.primary_temperature_C, p1.growth_pressure_mtorr, k=1)
        bp = list(cb[0].precursors) if cb else []
        rep_b = build_process_physical_representation(
            tgt, bp, p1.method_family, p1.primary_temperature_C, p1.primary_duration_min,
            pressure_mtorr=it.get("growth_pressure_mtorr") or p1.growth_pressure_mtorr,
            atmosphere_kind=it.get("atmosphere_kind") if mf_true != "bulk_solid_state" else p1.atmosphere_kind,
            stage1_pred=p1, allow_conservation_recovery=False,
        ) if bp else None
        b_vecs["Stage2NoPhysics_B"]["top1"].append(any(_canon_set(bp) == g for g in gt_precs) if bp else False)
        b_vecs["Stage2NoPhysics_B"]["conserved_or_cond"].append(bool(rep_b and (rep_b.accepted or rep_b.conditionally_accepted)))
        b_vecs["Stage2NoPhysics_B"]["method_ok"].append(p1.method_family == mf_true)

        # 4. ProcessFirst_D
        plan_d = planner.plan(
            tgt, desired_product_form=form_ctx,
            atmosphere_kind=it.get("atmosphere_kind") if mf_true != "bulk_solid_state" else None,
            pressure_mtorr=it.get("growth_pressure_mtorr"),
            top_k_precursors=5,
        )
        best_d = plan_d.get("best_route")
        b_vecs["ProcessFirst_D"]["top1"].append(bool(best_d and any(_canon_set(best_d["precursors"]) == g for g in gt_precs)))
        b_vecs["ProcessFirst_D"]["conserved_or_cond"].append(bool(best_d and (best_d["accepted"] or best_d["conditionally_accepted"])))
        b_vecs["ProcessFirst_D"]["method_ok"].append(plan_d["operating_domain"].get("method_family") == mf_true)

        # 5. GroundTruthCond
        c_gt = cond_sel.predict_sets(tgt, mf_true, gt_t if gt_t is not None else p1.primary_temperature_C, it.get("growth_pressure_mtorr"), atmosphere_kind=it.get("atmosphere_kind"), k=5, length_normalize=True)
        gt_ranked = []
        for cand in c_gt:
            rep = build_process_physical_representation(
                tgt, list(cand.precursors), mf_true, float(gt_t) if gt_t is not None else p1.primary_temperature_C,
                float(it.get("primary_duration_min") or p1.primary_duration_min),
                pressure_mtorr=it.get("growth_pressure_mtorr"), atmosphere_kind=it.get("atmosphere_kind") or p1.atmosphere_kind,
            )
            gt_ranked.append((2 if rep.accepted else (1 if rep.conditionally_accepted else 0), cand.log_prob + rep.physics_score, rep))
        gt_ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_gt = gt_ranked[0][2] if gt_ranked else None
        b_vecs["GroundTruthCond"]["top1"].append(bool(best_gt and any(_canon_set(best_gt.effective_precursors) == g for g in gt_precs)))
        b_vecs["GroundTruthCond"]["conserved_or_cond"].append(bool(best_gt and (best_gt.accepted or best_gt.conditionally_accepted)))
        b_vecs["GroundTruthCond"]["method_ok"].append(True)

        if gt_t is not None and pf_t is not None and best_d and best_d.get("T_C") is not None:
            t_errs_pf.append(abs(pf_t - float(gt_t)))
            t_errs_d.append(abs(float(best_d["T_C"]) - float(gt_t)))

    comps = [
        ("ProcessFirst_D_vs_PrecursorFirst_Matched__conserved_or_cond", "PrecursorFirst_Matched", "ProcessFirst_D", "conserved_or_cond"),
        ("ProcessFirst_D_vs_PrecursorFirst_Matched__precursor_top1", "PrecursorFirst_Matched", "ProcessFirst_D", "top1"),
        ("ProcessFirst_D_vs_PrecursorFirst_Matched__method_accuracy", "PrecursorFirst_Matched", "ProcessFirst_D", "method_ok"),
        ("ProcessFirst_D_vs_MethodAgnostic__conserved_or_cond", "MethodAgnostic", "ProcessFirst_D", "conserved_or_cond"),
        ("ProcessFirst_D_vs_Stage2NoPhysics_B__conserved_or_cond", "Stage2NoPhysics_B", "ProcessFirst_D", "conserved_or_cond"),
        ("GroundTruthCond_vs_ProcessFirst_D__precursor_top1", "ProcessFirst_D", "GroundTruthCond", "top1"),
    ]
    rows_stats = []
    raw_ps = []
    for lbl, sa, sb, mk in comps:
        va = np.array(b_vecs[sa][mk], dtype=float)
        vb = np.array(b_vecs[sb][mk], dtype=float)
        mc = _mcnemar_exact(va, vb)
        mc["comparison"] = lbl
        mc["bootstrap_95ci"] = _bootstrap_ci(vb - va)
        rows_stats.append(mc)
        raw_ps.append(mc["mcnemar_exact_p"])

    epf, ed = np.array(t_errs_pf, float), np.array(t_errs_d, float)
    _, wp_t = wilcoxon(epf, ed)
    raw_ps.append(float(wp_t))
    adj_ps = _holm(raw_ps)
    for i, r in enumerate(rows_stats):
        r["holm_bonferroni_p"] = adj_ps[i]

    # Also rerun the exact failure-mode holdout check from `run_validation_statistical_and_leakage_audit.py`
    from scripts.run_validation_statistical_and_leakage_audit import run_new_failure_holdout_benchmark
    fail_post = run_new_failure_holdout_benchmark(records, train_idx, val_idx, test_idx, planner)

    return {
        "n_paired": len(items),
        "paired_mcnemar_and_bootstrap": rows_stats,
        "continuous_temperature_mae": {
            "n_with_both_T": len(epf),
            "PrecursorFirst_Matched_mae_C": round(float(epf.mean()), 1),
            "ProcessFirst_D_mae_C": round(float(ed.mean()), 1),
            "mean_delta_D_minus_PF_C": round(float((ed - epf).mean()), 1),
            "bootstrap_95ci_delta_C": _bootstrap_ci(ed - epf),
            "wilcoxon_p": float(wp_t),
            "holm_bonferroni_p": adj_ps[-1],
        },
        "failure_holdout_after_anion_and_redox_fixes": fail_post,
    }


# ==============================================================================
# Task 6: Audit Source-Level Independence of Curated ALD Windows
# ==============================================================================

def task6_audit_ald_curated_source_independence(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    log.info("Task 6: Auditing source-level DOI/record provenance of curated ALD windows...")
    ald_props = json.load(open(DATA_DIR / "external" / "ald" / "ald_precursor_properties.json", encoding="utf-8"))
    curated_dois = {str(x.get("doi") or "").strip().lower() for x in ald_props if x.get("doi")}
    curated_by_prec = defaultdict(list)
    for x in ald_props:
        curated_by_prec[x["precursor"].lower()].append(x)

    # Check every curated DOI against train/val/test AtomicLimits records
    def _split_doi_set(indices):
        return {str(records[int(i)]["group_key"]).strip().lower() for i in indices if records[int(i)]["method_family"] == "atomic_layer_deposition"}

    tr_dois = _split_doi_set(train_idx)
    va_dois = _split_doi_set(val_idx)
    te_dois = _split_doi_set(test_idx)

    te_ald = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] == "atomic_layer_deposition"]
    te_exact_same_doi = 0
    for r in te_ald:
        if str(r["group_key"]).strip().lower() in curated_dois:
            te_exact_same_doi += 1

    # Inspect all clean AtomicLimits recipes (`structured_ald_extractions.csv`) separating IN-CURATED-DOI vs STRICTLY-EXTERNAL-DOI
    csv.field_size_limit(10_000_000)
    raw_ext = list(csv.DictReader(open(DATA_DIR / "external" / "ald" / "structured_ald_extractions.csv", encoding="utf-8", errors="ignore")))
    from scripts.investigate_ald_temperature_bias import _parse_temp_clean

    in_doi_errs, ext_doi_errs, ext_doi_bias = [], [], []
    n_ext_matched = 0
    n_ext_total = 0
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
        matches = curated_by_prec.get(pa.lower(), [])
        wins = [parse_ald_temperature_range(m.get("temperature_range")) for m in matches]
        wins = [w for w in wins if w is not None]
        is_same_doi = doi in curated_dois
        if not is_same_doi:
            n_ext_total += 1
        if wins:
            cur_t = float(np.mean([w["recommended_T_C"] for w in wins]))
            if is_same_doi:
                in_doi_errs.append(abs(cur_t - t_mid))
            else:
                n_ext_matched += 1
                ext_doi_errs.append(abs(cur_t - t_mid))
                ext_doi_bias.append(cur_t - t_mid)

    cov_pct = round(100.0 * n_ext_matched / max(n_ext_total, 1), 1)
    ext_mae = round(float(np.mean(ext_doi_errs)), 1) if ext_doi_errs else None
    return {
        "curated_entries_total": len(ald_props),
        "unique_curated_dois": len(curated_dois),
        "curated_doi_overlap_by_split": {
            "in_train_ald": len(curated_dois & tr_dois),
            "in_val_ald": len(curated_dois & va_dois),
            "in_test13_ald": len(curated_dois & te_dois),
            "test13_rows_from_exact_same_curated_doi": f"{te_exact_same_doi}/{len(te_ald)}",
        },
        "circular_same_doi_vs_source_independent_curated_eval": {
            "same_doi_curated_matches_n": len(in_doi_errs),
            "same_doi_curated_mae_C": round(float(np.mean(in_doi_errs)), 1) if in_doi_errs else None,
            "strictly_independent_doi_ald_pool_n": n_ext_total,
            "strictly_independent_doi_curated_matches_n": n_ext_matched,
            "strictly_independent_doi_curated_coverage": round(n_ext_matched / max(n_ext_total, 1), 4),
            "strictly_independent_doi_curated_mae_C": ext_mae,
            "strictly_independent_doi_curated_signed_bias_C": round(float(np.mean(ext_doi_bias)), 1) if ext_doi_bias else None,
        },
        "provenance_conclusion": f"The 17-entry curated ALD table overlaps {te_exact_same_doi}/{len(te_ald)} test13 rows by exact same DOI (causing {round(float(np.mean(in_doi_errs)), 1) if in_doi_errs else None} C same-DOI MAE). Across {n_ext_total} strictly DOI-independent AtomicLimits recipes, curated coverage is {cov_pct}% ({n_ext_matched}/{n_ext_total}) with {ext_mae} C MAE because precursor-only tables ignore co-reactant and substrate variation.",
    }


# ==============================================================================
# Task 7: Independently Verify Physical Models Against Reference Benchmarks
# ==============================================================================

def task7_reference_physics_verification() -> dict[str, Any]:
    log.info("Task 7: Verifying physical models against primary NIST-JANAF / Nernst / Ellingham / Knudsen references...")
    # 1. Canonical Reactions vs Published NIST-JANAF / Barin Equilibrium Temperatures & Standard dG°(T)
    # Ref A: CaCO3 -> CaO + CO2 (T_eq @ 1 bar CO2 ~ 1168 K / 895 C; dG°(1000 K) ~ +25.4 kJ/mol)
    # Ref B: MgCO3 -> MgO + CO2 (T_eq @ 1 bar CO2 ~ 670 K / 397 C)
    # Ref C: BaCO3 -> BaO + CO2 (very refractory, T_eq @ 1 bar CO2 > 1600 K)
    # Ref D: 2 Fe + O2 -> 2 FeO (1000 K: dG° ~ -412 kJ/mol O2)
    # Ref E: 2 Co + O2 -> 2 CoO (1000 K: dG° ~ -330 kJ/mol O2)
    # Ref F: 2 Ni + O2 -> 2 NiO (1000 K: dG° ~ -296 kJ/mol O2)
    t_grid = [600.0, 800.0, 1000.0, 1200.0, 1400.0]
    r_caco3 = reaction_gibbs([SpeciesSpec("CaCO3", "condensed")], [SpeciesSpec("CaO", "condensed"), SpeciesSpec("CO2", "gas")], list(range(600, 1501, 25)))
    r_mgco3 = reaction_gibbs([SpeciesSpec("MgCO3", "condensed")], [SpeciesSpec("MgO", "condensed"), SpeciesSpec("CO2", "gas")], list(range(400, 1101, 25)))
    r_baco3 = reaction_gibbs([SpeciesSpec("BaCO3", "condensed")], [SpeciesSpec("BaO", "condensed"), SpeciesSpec("CO2", "gas")], [1000.0, 1200.0, 1400.0])

    def _interp_t_eq(res):
        for tk, dg in zip(res.T_K, res.dG0_kJ):
            if dg is not None and dg <= 0.0:
                return round(float(tk - 273.15), 1)
        return None

    caco3_teq_C = _interp_t_eq(r_caco3)
    mgco3_teq_C = _interp_t_eq(r_mgco3)

    # 2. Exact Analytical Nernst Pressure Law Check:
    # CaCO3 -> CaO + CO2 (nu_CO2 = +1): dG(T, p2) - dG(T, p1) must equal R * T * ln(p2 / p1) / 1000
    r_p1 = reaction_gibbs([SpeciesSpec("CaCO3", "condensed")], [SpeciesSpec("CaO", "condensed"), SpeciesSpec("CO2", "gas")], [1000.0], gas_partial_pressures_bar={"CO2": 1.0})
    r_p2 = reaction_gibbs([SpeciesSpec("CaCO3", "condensed")], [SpeciesSpec("CaO", "condensed"), SpeciesSpec("CO2", "gas")], [1000.0], gas_partial_pressures_bar={"CO2": 4e-4})
    nernst_calc = float(r_p2.dG_kJ[0] - r_p1.dG_kJ[0])
    nernst_exact = (R * 1000.0 * math.log(4e-4 / 1.0)) / 1000.0
    nernst_abs_err_kJ = abs(nernst_calc - nernst_exact)

    # 3. Ellingham Oxidation Reactions at 1000 K (vs NIST-JANAF standard references, in kJ/mol O2)
    ellingham_checks = []
    specs = [
        ("2 Fe + O2 -> 2 FeO", [SpeciesSpec("Fe", "condensed"), SpeciesSpec("O2", "gas")], [SpeciesSpec("FeO", "condensed")], -412.2),
        ("2 Co + O2 -> 2 CoO", [SpeciesSpec("Co", "condensed"), SpeciesSpec("O2", "gas")], [SpeciesSpec("CoO", "condensed")], -331.4),
        ("2 Ni + O2 -> 2 NiO", [SpeciesSpec("Ni", "condensed"), SpeciesSpec("O2", "gas")], [SpeciesSpec("NiO", "condensed")], -298.8),
    ]
    for lbl, r_sp, p_sp, ref_val in specs:
        out_r = reaction_gibbs(r_sp, p_sp, [1000.0])
        o2_nu = abs(float((out_r.coefficients or {}).get("O2", 1.0))) or 1.0
        raw_val = float(out_r.dG0_kJ[0]) if out_r.dG0_kJ and out_r.dG0_kJ[0] is not None else None
        per_mol_o2 = (raw_val / o2_nu) if raw_val is not None else None
        ellingham_checks.append({
            "reaction": lbl,
            "status": out_r.status,
            "missing": list(out_r.missing),
            "o2_stoich_in_1mol_product_basis": o2_nu,
            "model_dG0_1000K_kJ_per_mol_oxide": round(raw_val, 2) if raw_val is not None else None,
            "model_dG0_1000K_kJ_per_molO2": round(per_mol_o2, 2) if per_mol_o2 is not None else None,
            "janaf_reference_kJ_per_molO2": ref_val,
            "abs_diff_kJ_per_molO2": round(abs(per_mol_o2 - ref_val), 2) if per_mol_o2 is not None else None,
        })

    # 4. Predominance pO2 boundary check for Cu2O -> CuO at 1000 K:
    # Low pO2 (1e-10 bar) favors Cu/Cu2O; ambient pO2 (0.21 bar) favors CuO!
    pred_cu_low = predominance("Cu", 1000.0, GasPotentialSpec({"O2": 1e-10}), include_vapour=False)
    pred_cu_hi = predominance("Cu", 1000.0, GasPotentialSpec({"O2": 0.21}), include_vapour=False)

    # 5. Analytical Kinetic Theory Gas Mean-Free-Path Check (T=800 K, P=10 mTorr)
    p_pa = 10.0 * 1.333223684e-6 * 1e5
    lam_exact_cm = 100.0 * (1.380649e-23 * 800.0) / (math.sqrt(2.0) * math.pi * (3.5e-10 ** 2) * p_pa)
    lam_model_cm = _plume_mean_free_path_m(800.0, 10.0)["mean_free_path_cm"]

    return {
        "carbonate_decomposition_T_eq_1bar": {
            "CaCO3_model_Teq_C": caco3_teq_C,
            "CaCO3_janaf_ref_Teq_C": 895.0,
            "MgCO3_model_Teq_C": mgco3_teq_C,
            "MgCO3_janaf_ref_Teq_C": 397.0,
            "BaCO3_1400K_dG0_kJ_mol": round(float(r_baco3.dG0_kJ[-1]), 2),
        },
        "analytical_nernst_law_residual_kJ_mol": round(nernst_abs_err_kJ, 8),
        "ellingham_1000K_benchmarks": ellingham_checks,
        "cu_predominance_oxygen_check_1000K": {
            "low_pO2_1e-10_bar": pred_cu_low.stable_phase,
            "air_pO2_0.21_bar": pred_cu_hi.stable_phase,
            "expected_switch_confirmed": pred_cu_low.stable_phase in ("Cu", "Cu2O") and pred_cu_hi.stable_phase == "CuO",
        },
        "knudsen_mean_free_path_cm_800K_10mTorr": {
            "model_cm": lam_model_cm,
            "analytical_exact_cm": round(lam_exact_cm, 3),
            "rel_error": round(abs(lam_model_cm - round(lam_exact_cm, 3)) / lam_exact_cm, 6),
        },
    }


# ==============================================================================
# Task 8: Strictly External Future-Literature Temporal Benchmark (2021-2024)
# ==============================================================================

def task8_temporal_external_benchmark(
    records: list[dict[str, Any]],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    log.info("Task 8: Evaluating strictly temporal future-literature holdout (2021-2024 unseen papers & targets)...")
    trv_dois = {str(records[int(i)]["group_key"]).lower() for i in np.concatenate([train_idx, val_idx]) if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in np.concatenate([train_idx, val_idx])}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in np.concatenate([train_idx, val_idx])}

    ev30 = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_red = {p.reduced for x in ev30 if (p := try_parse(x["target"])[0]) is not None}

    rdf = pd.read_parquet(REC_PATH, columns=["doi", "target", "precursors", "max_heating_T_C", "atmosphere_at_max_T", "year"])
    future = rdf[(rdf["year"] >= 2021) & (rdf["year"] <= 2024)].dropna(subset=["target"])

    future_items = []
    seen_targets = set()
    for row in future.to_dict("records"):
        doi = str(row.get("doi") or "").strip().lower()
        tgt = str(row["target"]).strip()
        pt, _ = try_parse(tgt)
        if pt is None or pt.reduced in seen_targets:
            continue
        if (doi and doi in trv_dois) or (pt.reduced in trv_red) or (_chemsys(tgt) in trv_cs) or (pt.reduced in f_red):
            continue
        rp = row.get("precursors")
        pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
        if not pr:
            continue
        seen_targets.add(pt.reduced)
        future_items.append({**row, "gt_precs": _canon_set(pr), "reduced": pt.reduced})
        if len(future_items) >= 150:
            break

    elem_sel = ElementSelectorModel.load(CKPT_MATCHED / "element_selector")
    qxgb_T = QuantileXGB.load(CKPT_MATCHED / "conditions" / "xgb_T_C.json")

    pf_top1, pf_acc, pf_t_err = [], [], []
    d_top1, d_acc, d_t_err, d_cov80, d_dag = [], [], [], [], []
    for it in future_items:
        tgt = str(it["target"])
        gt_p = it["gt_precs"]
        gt_t = float(it["max_heating_T_C"]) if pd.notna(it.get("max_heating_T_C")) else None

        # PrecursorFirst_Matched
        try:
            es_p = list(elem_sel.predict(tgt, k=1).candidates[0].precursors)
            xr = reaction_features(tgt, tuple(es_p)).reshape(1, -1)
            t_es = float(qxgb_T.predict_raw(xr)[0][0, 1])
            rep_es = build_process_physical_representation(tgt, es_p, "bulk_solid_state", t_es, 360.0)
            pf_top1.append(_canon_set(es_p) == gt_p)
            pf_acc.append(bool(rep_es.accepted))
            if gt_t is not None:
                pf_t_err.append(abs(t_es - gt_t))
        except Exception:
            pf_top1.append(False); pf_acc.append(False)

        # ProcessFirst_Integrated
        res = planner.plan(tgt, desired_product_form="bulk_powder", top_k_precursors=5)
        best = res.get("best_route")
        d_top1.append(bool(best and _canon_set(best["precursors"]) == gt_p))
        d_acc.append(bool(best and best["accepted"]))
        if best and best.get("process_graph"):
            d_dag.append(bool(best["process_graph"].get("dag_valid")))
        if best and best.get("T_C") is not None and gt_t is not None:
            d_t_err.append(abs(float(best["T_C"]) - gt_t))
            iv80 = best["physics_report"].get("temperature_recommendation", {}).get("conformal_interval_80_C")
            if iv80:
                d_cov80.append(bool(iv80[0] <= gt_t <= iv80[1]))

    mc_acc = _mcnemar_exact(np.array(pf_acc, float), np.array(d_acc, float))
    mc_t1 = _mcnemar_exact(np.array(pf_top1, float), np.array(d_top1, float))
    return {
        "n_future_unseen_targets_2021_to_2024": len(future_items),
        "strictly_zero_doi_target_chemsys_overlap": True,
        "PrecursorFirst_Matched": {
            "precursor_top1_exact": round(float(np.mean(pf_top1)), 4),
            "strict_accepted_rate": round(float(np.mean(pf_acc)), 4),
            "temp_mae_C": round(float(np.mean(pf_t_err)), 1) if pf_t_err else None,
        },
        "ProcessFirst_Integrated": {
            "precursor_top1_exact": round(float(np.mean(d_top1)), 4),
            "strict_accepted_rate": round(float(np.mean(d_acc)), 4),
            "temp_mae_C": round(float(np.mean(d_t_err)), 1) if d_t_err else None,
            "conformal_q80_coverage": round(float(np.mean(d_cov80)), 4) if d_cov80 else None,
            "dag_valid_rate": round(float(np.mean(d_dag)), 4) if d_dag else None,
        },
        "mcnemar_strict_accepted_ProcessFirst_vs_PrecursorFirst": mc_acc,
        "mcnemar_precursor_top1_ProcessFirst_vs_PrecursorFirst": mc_t1,
    }


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_PF / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_PF / "process_precursor_selector.pt")
    agn_sel = ProcessPrecursorSelector.load(CKPT_PF / "agnostic_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)

    t2 = task2_impurity_without_leakage(records, train_idx, val_idx, test_idx)
    t5 = task5_rerun_paired_and_failure_after_fixes(records, train_idx, val_idx, test_idx, proc_pred, cond_sel, agn_sel, planner)
    t6 = task6_audit_ald_curated_source_independence(records, train_idx, val_idx, test_idx)
    t7 = task7_reference_physics_verification()
    t8 = task8_temporal_external_benchmark(records, train_idx, val_idx, planner)

    report = {
        "execution_time_s": round(time.time() - t0, 2),
        "task2_impurity_without_leakage": t2,
        "task5_paired_ablations_and_holdout_post_fix": t5,
        "task6_ald_curated_source_independence": t6,
        "task7_reference_physics_verification": t7,
        "task8_temporal_external_benchmark_2021_2024": t8,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved remaining essential & recommended validations to %s (%.1fs)", OUT_JSON, time.time() - t0)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
