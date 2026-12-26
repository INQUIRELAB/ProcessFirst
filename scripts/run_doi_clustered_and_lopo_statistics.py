"""Publication-Clustered Statistical Robustness Audit:
  1. DOI-Clustered Paired Bootstrap (Essential, B=10,000 cluster resamples with replacement)
     computing both record-level and publication-weighted 95% CIs + paired cluster tests.
  2. Publication-Weighted Admissibility Difference (Strongly recommended, equal weight 1/G per
     unique DOI/publication group regardless of records-per-paper multiplicity).
  3. Leave-One-Publication-Group-Out (LOPO) Sensitivity (Recommended, exact jackknife across
     all G publication groups reporting [min, median, max] and most influential groups).

Evaluated cleanly across:
  - Cohort A1: Stratified Multi-Process Unseen Test Cohort (N=220, 120 bulk + 100 thin-film)
    at DOI / library-ID cluster granularity (G=218).
  - Cohort A2: Same Stratified N=220 with ALL 100 HTEM combinatorial libraries collapsed into ONE
    single macro-facility cluster ("HTEM_FACILITY_ALL_100", G=119; facility dominance stress-test).
  - Cohort B: Strictly External Temporal Future-Literature Holdout (2021-2024, N=150, G=125 DOIs).
  - Cohort C: Natural Uniform Unseen Test Cohort (N=220, ~99% bulk solid-state).

Outputs:
  - reports/validation/doi_clustered_and_lopo_statistics.json
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ttest_1samp, wilcoxon

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import (
    ProcessFirstSynthesisPlanner,
    canonicalize_product_form,
)
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.models.conditions.features import reaction_features
from synthesis_planner.models.conditions.models import QuantileXGB
from synthesis_planner.models.precursors.element_selector import ElementSelectorModel
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("doi_clustered_stats")

CKPT_PF = CHECKPOINT_DIR / "process_first"
CKPT_MATCHED = CHECKPOINT_DIR / "matched_partition"
REC_PATH = PROCESSED_DIR / "records.parquet"
OUT_JSON = REPORTS_DIR / "validation" / "doi_clustered_and_lopo_statistics.json"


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


def _cluster_metrics(
    a_vals: np.ndarray | list[float],
    b_vals: np.ndarray | list[float],
    clusters: list[str],
    comparison_label: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute DOI-clustered paired bootstrap CIs, publication-weighted diff, & LOPO sensitivity."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    d = b - a

    grp_indices: dict[str, list[int]] = defaultdict(list)
    for idx, c in enumerate(clusters):
        grp_indices[str(c)].append(idx)

    grp_names = list(grp_indices.keys())
    g_count = len(grp_names)
    grp_a = np.array([a[grp_indices[g]].mean() for g in grp_names], dtype=float)
    grp_b = np.array([b[grp_indices[g]].mean() for g in grp_names], dtype=float)
    grp_d = grp_b - grp_a
    grp_n = np.array([len(grp_indices[g]) for g in grp_names], dtype=float)
    grp_sum_d = grp_d * grp_n
    tot_n = float(grp_n.sum())

    rec_rate_a = float(a.mean())
    rec_rate_b = float(b.mean())
    rec_delta = float(d.mean())
    pub_rate_a = float(grp_a.mean())
    pub_rate_b = float(grp_b.mean())
    pub_delta = float(grp_d.mean())

    try:
        _, pub_wilcoxon_p = wilcoxon(grp_d) if np.any(grp_d != 0) else (0.0, 1.0)
    except Exception:
        pub_wilcoxon_p = 1.0
    try:
        _, pub_ttest_p = ttest_1samp(grp_d, 0.0) if np.std(grp_d) > 0 else (0.0, 1.0)
    except Exception:
        pub_ttest_p = 1.0

    # DOI-clustered paired bootstrap (vectorized cluster index sampling)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, g_count, size=(n_boot, g_count))
    rec_num = grp_sum_d[boot_idx].sum(axis=1)
    rec_den = np.maximum(grp_n[boot_idx].sum(axis=1), 1.0)
    boot_rec_deltas = rec_num / rec_den
    boot_pub_deltas = grp_d[boot_idx].mean(axis=1)

    rec_ci = [round(float(np.percentile(boot_rec_deltas, 2.5)), 4), round(float(np.percentile(boot_rec_deltas, 97.5)), 4)]
    pub_ci = [round(float(np.percentile(boot_pub_deltas, 2.5)), 4), round(float(np.percentile(boot_pub_deltas, 97.5)), 4)]

    # Leave-One-Publication-Group-Out (LOPO) sensitivity
    lopo_rec_deltas = []
    lopo_pub_deltas = []
    influence_rows = []
    for i, g in enumerate(grp_names):
        den_minus = tot_n - grp_n[i]
        d_rec_minus = float((grp_sum_d.sum() - grp_sum_d[i]) / max(den_minus, 1.0))
        d_pub_minus = float((grp_d.sum() - grp_d[i]) / max(g_count - 1, 1))
        lopo_rec_deltas.append(d_rec_minus)
        lopo_pub_deltas.append(d_pub_minus)
        influence_rows.append({
            "group": g,
            "n_records": int(grp_n[i]),
            "group_delta": round(float(grp_d[i]), 4),
            "rec_delta_without_group": round(d_rec_minus, 4),
            "pub_delta_without_group": round(d_pub_minus, 4),
            "abs_rec_shift": round(abs(d_rec_minus - rec_delta), 5),
        })

    influence_rows.sort(key=lambda x: x["abs_rec_shift"], reverse=True)

    return {
        "comparison": comparison_label,
        "n_records": int(len(a)),
        "n_unique_clusters": g_count,
        "max_cluster_size": int(grp_n.max()),
        "multi_record_clusters_n": int((grp_n > 1).sum()),
        "record_weighted": {
            "rate_A": round(rec_rate_a, 4),
            "rate_B": round(rec_rate_b, 4),
            "delta_B_minus_A": round(rec_delta, 4),
            "doi_clustered_bootstrap_95ci": rec_ci,
        },
        "publication_weighted": {
            "rate_A": round(pub_rate_a, 4),
            "rate_B": round(pub_rate_b, 4),
            "delta_B_minus_A": round(pub_delta, 4),
            "doi_clustered_bootstrap_95ci": pub_ci,
            "cluster_wilcoxon_p": float(pub_wilcoxon_p),
            "cluster_paired_ttest_p": float(pub_ttest_p),
        },
        "leave_one_publication_out_sensitivity": {
            "n_lopo_folds": g_count,
            "rec_delta_min": round(float(min(lopo_rec_deltas)), 4),
            "rec_delta_median": round(float(np.median(lopo_rec_deltas)), 4),
            "rec_delta_max": round(float(max(lopo_rec_deltas)), 4),
            "all_folds_strictly_positive_rec": bool(min(lopo_rec_deltas) > 0),
            "pub_delta_min": round(float(min(lopo_pub_deltas)), 4),
            "pub_delta_median": round(float(np.median(lopo_pub_deltas)), 4),
            "pub_delta_max": round(float(max(lopo_pub_deltas)), 4),
            "all_folds_strictly_positive_pub": bool(min(lopo_pub_deltas) > 0),
            "top5_most_influential_groups": influence_rows[:5],
        },
    }


def _eval_cohort_matched(
    items: list[dict[str, Any]],
    elem_sel: ElementSelectorModel,
    qxgb_T: QuantileXGB,
    atm_xgb: xgb.XGBClassifier,
    atm_cls: list[str],
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, list[float]]:
    vecs: dict[str, list[float]] = {
        "pf_adm": [], "ma_adm": [], "b_adm": [], "d_adm": [],
        "pf_mok": [], "d_mok": [],
    }
    for it in items:
        tgt = str(it["target_material"])
        mf_true = str(it["method_family"])
        form_ctx = it.get("product_form") or "unknown"

        # 1. PrecursorFirst_Matched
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
        vecs["pf_adm"].append(1.0 if (rep_pf and (rep_pf.accepted or rep_pf.conditionally_accepted)) else 0.0)
        vecs["pf_mok"].append(1.0 if mf_true == "bulk_solid_state" else 0.0)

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
        vecs["ma_adm"].append(1.0 if (rep_ag and (rep_ag.accepted or rep_ag.conditionally_accepted)) else 0.0)

        # 3. Stage2NoPhysics_B
        cb = cond_sel.predict_sets(tgt, p1.method_family, p1.primary_temperature_C, p1.growth_pressure_mtorr, k=1)
        bp = list(cb[0].precursors) if cb else []
        rep_b = build_process_physical_representation(
            tgt, bp, p1.method_family, p1.primary_temperature_C, p1.primary_duration_min,
            pressure_mtorr=it.get("growth_pressure_mtorr") or p1.growth_pressure_mtorr,
            atmosphere_kind=it.get("atmosphere_kind") if mf_true != "bulk_solid_state" else p1.atmosphere_kind,
            stage1_pred=p1, allow_conservation_recovery=False,
        ) if bp else None
        vecs["b_adm"].append(1.0 if (rep_b and (rep_b.accepted or rep_b.conditionally_accepted)) else 0.0)

        # 4. ProcessFirst_D
        plan_d = planner.plan(
            tgt, desired_product_form=form_ctx,
            atmosphere_kind=it.get("atmosphere_kind") if mf_true != "bulk_solid_state" else None,
            pressure_mtorr=it.get("growth_pressure_mtorr"),
            top_k_precursors=5,
        )
        best_d = plan_d.get("best_route")
        vecs["d_adm"].append(1.0 if (best_d and (best_d["accepted"] or best_d["conditionally_accepted"])) else 0.0)
        vecs["d_mok"].append(1.0 if plan_d["operating_domain"].get("method_family") == mf_true else 0.0)
    return vecs


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_PF / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_PF / "process_precursor_selector.pt")
    agn_sel = ProcessPrecursorSelector.load(CKPT_PF / "agnostic_precursor_selector.pt")
    elem_sel = ElementSelectorModel.load(CKPT_MATCHED / "element_selector")
    qxgb_T = QuantileXGB.load(CKPT_MATCHED / "conditions" / "xgb_T_C.json")
    atm_cls = json.loads((CKPT_MATCHED / "conditions" / "atmosphere_classes.json").read_text(encoding="utf-8"))
    atm_xgb = xgb.XGBClassifier()
    atm_xgb.load_model(CKPT_MATCHED / "conditions" / "xgb_atmosphere.json")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)

    # --- Cohort A: Stratified N=220 (120 bulk + 100 thin film) ---
    log.info("1/3 Running clustered statistics on Stratified N=220 (DOI/Library & HTEM-Collapsed)...")
    rng77 = np.random.default_rng(77)
    bulk_pool = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] == "bulk_solid_state" and records[int(i)]["precursor_names"]]
    tf_pool = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] != "bulk_solid_state" and records[int(i)]["precursor_names"]]
    strat_items = [bulk_pool[int(i)] for i in rng77.choice(len(bulk_pool), size=120, replace=False)] + tf_pool[:100]
    v_strat = _eval_cohort_matched(strat_items, elem_sel, qxgb_T, atm_xgb, atm_cls, proc_pred, cond_sel, agn_sel, planner)

    cl_granular = [str(it["group_key"]).strip().lower() for it in strat_items]
    cl_macro_htem = [
        ("HTEM_FACILITY_ALL_100" if it.get("source_database") == "HTEM" else str(it["group_key"]).strip().lower())
        for it in strat_items
    ]

    cohort_a1 = [
        _cluster_metrics(v_strat["pf_adm"], v_strat["d_adm"], cl_granular, "ProcessFirst_D_vs_PrecursorFirst_Matched__admissible"),
        _cluster_metrics(v_strat["ma_adm"], v_strat["d_adm"], cl_granular, "ProcessFirst_D_vs_MethodAgnostic__admissible"),
        _cluster_metrics(v_strat["b_adm"], v_strat["d_adm"], cl_granular, "ProcessFirst_D_vs_Stage2NoPhysics_B__admissible"),
        _cluster_metrics(v_strat["pf_mok"], v_strat["d_mok"], cl_granular, "ProcessFirst_D_vs_PrecursorFirst_Matched__method_accuracy"),
    ]
    cohort_a2_macro = [
        _cluster_metrics(v_strat["pf_adm"], v_strat["d_adm"], cl_macro_htem, "ProcessFirst_D_vs_PrecursorFirst_Matched__admissible__HTEM_COLLAPSED"),
        _cluster_metrics(v_strat["ma_adm"], v_strat["d_adm"], cl_macro_htem, "ProcessFirst_D_vs_MethodAgnostic__admissible__HTEM_COLLAPSED"),
        _cluster_metrics(v_strat["b_adm"], v_strat["d_adm"], cl_macro_htem, "ProcessFirst_D_vs_Stage2NoPhysics_B__admissible__HTEM_COLLAPSED"),
    ]

    # --- Cohort B: Strictly External Temporal Future-Literature Holdout (2021-2024, N=150, G=125 DOIs) ---
    log.info("2/3 Running clustered statistics on External Temporal 2021-2024 Holdout (N=150, G=125 DOIs)...")
    trv_idx = np.concatenate([train_idx, val_idx])
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in trv_idx if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in trv_idx}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in trv_idx}

    rdf = pd.read_parquet(REC_PATH, columns=["doi", "target", "precursors", "year"])
    future = rdf[(rdf["year"] >= 2021) & (rdf["year"] <= 2024)].dropna(subset=["target"])
    future_items, seen_red = [], set()
    for row in future.to_dict("records"):
        doi = str(row.get("doi") or "").strip().lower()
        tgt = str(row["target"]).strip()
        pt, _ = try_parse(tgt)
        if pt is None or pt.reduced in seen_red:
            continue
        if (doi and doi in trv_dois) or (pt.reduced in trv_red) or (_chemsys(tgt) in trv_cs) or (pt.reduced in f_red):
            continue
        rp = row.get("precursors")
        pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
        if not pr:
            continue
        seen_red.add(pt.reduced)
        future_items.append({"doi": doi or pt.reduced, "target": tgt, "gt_precs": _canon_set(pr)})
        if len(future_items) >= 150:
            break

    f_pf_adm, f_d_adm, f_pf_t1, f_d_t1, f_clusters = [], [], [], [], []
    for it in future_items:
        tgt, gt_p = it["target"], it["gt_precs"]
        f_clusters.append(it["doi"])
        try:
            es_p = list(elem_sel.predict(tgt, k=1).candidates[0].precursors)
            xr = reaction_features(tgt, tuple(es_p)).reshape(1, -1)
            t_es = float(qxgb_T.predict_raw(xr)[0][0, 1])
            rep_es = build_process_physical_representation(tgt, es_p, "bulk_solid_state", t_es, 360.0)
            f_pf_adm.append(1.0 if rep_es.accepted else 0.0)
            f_pf_t1.append(1.0 if _canon_set(es_p) == gt_p else 0.0)
        except Exception:
            f_pf_adm.append(0.0)
            f_pf_t1.append(0.0)
        res = planner.plan(tgt, desired_product_form="bulk_powder", top_k_precursors=5)
        best = res.get("best_route") or {}
        f_d_adm.append(1.0 if (best and best.get("accepted")) else 0.0)
        f_d_t1.append(1.0 if (best and _canon_set(best["precursors"]) == gt_p) else 0.0)

    cohort_b_temp = [
        _cluster_metrics(f_pf_adm, f_d_adm, f_clusters, "Temporal2021_2024_ProcessFirst_vs_PrecursorFirst__strict_accepted"),
        _cluster_metrics(f_pf_t1, f_d_t1, f_clusters, "Temporal2021_2024_ProcessFirst_vs_PrecursorFirst__precursor_top1"),
    ]

    # --- Cohort C: Natural Uniform Test Sample (N=220, ~99% bulk) ---
    log.info("3/3 Running clustered statistics on Natural Uniform Unseen Test Cohort (N=220)...")
    rng42 = np.random.default_rng(42)
    unif_items = [records[int(i)] for i in rng42.choice(test_idx, size=min(220, len(test_idx)), replace=False)]
    v_unif = _eval_cohort_matched(unif_items, elem_sel, qxgb_T, atm_xgb, atm_cls, proc_pred, cond_sel, agn_sel, planner)
    cl_unif = [str(it["group_key"]).strip().lower() for it in unif_items]
    cohort_c_unif = [
        _cluster_metrics(v_unif["pf_adm"], v_unif["d_adm"], cl_unif, "UniformTest220_ProcessFirst_D_vs_PrecursorFirst_Matched__admissible"),
        _cluster_metrics(v_unif["ma_adm"], v_unif["d_adm"], cl_unif, "UniformTest220_ProcessFirst_D_vs_MethodAgnostic__admissible"),
        _cluster_metrics(v_unif["b_adm"], v_unif["d_adm"], cl_unif, "UniformTest220_ProcessFirst_D_vs_Stage2NoPhysics_B__admissible"),
    ]

    out = {
        "execution_time_s": round(time.time() - t0, 2),
        "bootstrap_resamples": 10000,
        "cohort_A1_stratified_220_doi_or_library_clusters": cohort_a1,
        "cohort_A2_stratified_220_htem_collapsed_macro_cluster": cohort_a2_macro,
        "cohort_B_temporal_150_doi_clusters": cohort_b_temp,
        "cohort_C_uniform_220_doi_clusters": cohort_c_unif,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("Saved DOI-clustered & LOPO statistical audit to %s (%.1fs)", OUT_JSON, time.time() - t0)


if __name__ == "__main__":
    main()
