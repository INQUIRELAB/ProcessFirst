"""F01 — Final Publication-Level Statistical Analysis on Final Frozen Implementation.

Implements all F01 requirements:
  1. Uses the final R02 recommendation taxonomy (`RECOMMENDED` strict;
     `RECOMMENDED | CONDITIONAL_RECOMMENDATION` combined admissibility; strictly
     excluding Tier-3 `EXPLORATORY_PROPOSAL_ONLY` from admissibility).
  2. Runs 10,000-resample DOI-clustered paired bootstrap (`seed=42`) across:
       - Stratified_N220 (120 bulk + 100 thin film, granular DOI/library clusters)
       - Stratified_N220_HTEM_Collapsed (all HTEM libraries collapsed into one macro facility cluster)
       - Natural_Uniform_N220 (`seed=42` uniform unseen test sample)
       - Cleaned_External_N137 (2021-2024 future holdout with zero train/val AND zero dev-DOI overlap)
  3. Computes record-weighted and publication-weighted (1/G per unique DOI/cluster) comparisons,
     paired cluster tests (Wilcoxon & paired t-test), Holm-adjusted McNemar p-values, and
     exact Leave-One-Publication-Group-Out (LOPO) sensitivity.
  4. Reports paired differences SEPARATELY for:
       - precursor_top1_exact
       - strict_recommendation
       - combined_admissibility

Outputs:
  - reports/validation/f01_final_publication_statistics.json
  - reports/validation/F01_FINAL_PUBLICATION_STATISTICS.md
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest, ttest_1samp, wilcoxon

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import (
    _propagate_constraints_to_stage1,
    canonicalize_product_form,
)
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
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.operating_domain import (
    METHOD_DOMAIN_SPEC,
    check_domain_eligibility,
)
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("f01_final_pub_stats")

CKPT_PF = CHECKPOINT_DIR / "process_first"
CKPT_MATCHED = CHECKPOINT_DIR / "matched_partition"
REC_PATH = PROCESSED_DIR / "records.parquet"
BENCH_DIR = REPORTS_DIR / "benchmark"
VAL_DIR = REPORTS_DIR / "validation"

EVAL_N30_PATH = BENCH_DIR / "ablation_frozen_eval_set_n30.json"
EVAL_N100_PATH = BENCH_DIR / "frozen_independent_eval_set_n100.json"
MANIFEST_PATH = VAL_DIR / "phase1_frozen_manifest.json"
OUT_JSON = VAL_DIR / "f01_final_publication_statistics.json"
OUT_MD = VAL_DIR / "F01_FINAL_PUBLICATION_STATISTICS.md"

N_BOOT = 10000
SEARCH_K = 32
SEARCH_BEAM = 32
SEARCH_PER_EL = 12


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


def _final_status_from_rep(method: str, rep: Any) -> str:
    """Final R02 status taxonomy: Tier-3 exploratory never enters strict or combined admissibility."""
    if rep is None:
        return "NO_PROPOSAL"
    if (not getattr(rep, "accepted", False)) and (not getattr(rep, "conditionally_accepted", False)):
        if not getattr(rep, "growth_feasible", True):
            return "GROWTH_INFEASIBLE"
        return "GUARD_BLOCKED"
    tier = METHOD_DOMAIN_SPEC.get(method, {}).get("tier", "TIER_3_EXPLORATORY_ONLY")
    if tier == "TIER_3_EXPLORATORY_ONLY":
        return "EXPLORATORY_PROPOSAL_ONLY"
    if getattr(rep, "accepted", False):
        return "RECOMMENDED"
    if getattr(rep, "conditionally_accepted", False):
        return "CONDITIONAL_RECOMMENDATION"
    return "GUARD_BLOCKED"


def _holm(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_vals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return [float(x) for x in adj]


def _cluster_metrics(
    a_vals: list[float],
    b_vals: list[float],
    clusters: list[str],
    comparison_label: str,
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict[str, Any]:
    """10,000-resample DOI-clustered paired bootstrap, publication-weighted tests, LOPO, and McNemar."""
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

    # Paired record-level McNemar exact test
    a_bool = a > 0.5
    b_bool = b > 0.5
    n11 = int((a_bool & b_bool).sum())
    n00 = int((~a_bool & ~b_bool).sum())
    n10 = int((b_bool & ~a_bool).sum())
    n01 = int((a_bool & ~b_bool).sum())
    mcnemar_p = float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue) if (n10 + n01) > 0 else 1.0

    # Cluster-level paired tests
    try:
        _, pub_wilcoxon_p = wilcoxon(grp_d) if np.any(grp_d != 0) else (0.0, 1.0)
    except Exception:
        pub_wilcoxon_p = 1.0
    try:
        _, pub_ttest_p = ttest_1samp(grp_d, 0.0) if np.std(grp_d) > 0 else (0.0, 1.0)
    except Exception:
        pub_ttest_p = 1.0

    # 10,000-resample DOI-clustered paired bootstrap
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, g_count, size=(n_boot, g_count))
    boot_rec_deltas = grp_sum_d[boot_idx].sum(axis=1) / np.maximum(grp_n[boot_idx].sum(axis=1), 1.0)
    boot_pub_deltas = grp_d[boot_idx].mean(axis=1)
    rec_ci = [round(float(np.percentile(boot_rec_deltas, 2.5)), 4), round(float(np.percentile(boot_rec_deltas, 97.5)), 4)]
    pub_ci = [round(float(np.percentile(boot_pub_deltas, 2.5)), 4), round(float(np.percentile(boot_pub_deltas, 97.5)), 4)]

    # Exact Leave-One-Publication-Group-Out (LOPO) sensitivity
    lopo_rec, lopo_pub, infl = [], [], []
    for i, g in enumerate(grp_names):
        dr = float((grp_sum_d.sum() - grp_sum_d[i]) / max(tot_n - grp_n[i], 1.0))
        dp = float((grp_d.sum() - grp_d[i]) / max(g_count - 1, 1))
        lopo_rec.append(dr)
        lopo_pub.append(dp)
        infl.append({
            "group": g,
            "n_records": int(grp_n[i]),
            "group_delta": round(float(grp_d[i]), 4),
            "rec_delta_without_group": round(dr, 4),
            "pub_delta_without_group": round(dp, 4),
            "abs_rec_shift": round(abs(dr - rec_delta), 5),
        })
    infl.sort(key=lambda x: x["abs_rec_shift"], reverse=True)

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
            "mcnemar_counts": {"n11": n11, "n00": n00, "n10_B_only": n10, "n01_A_only": n01},
            "mcnemar_p_raw": mcnemar_p,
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
            "rec_delta_min": round(float(min(lopo_rec)), 4),
            "rec_delta_median": round(float(np.median(lopo_rec)), 4),
            "rec_delta_max": round(float(max(lopo_rec)), 4),
            "all_folds_strictly_positive_rec": bool(min(lopo_rec) > 0),
            "pub_delta_min": round(float(min(lopo_pub)), 4),
            "pub_delta_median": round(float(np.median(lopo_pub)), 4),
            "pub_delta_max": round(float(max(lopo_pub)), 4),
            "all_folds_strictly_positive_pub": bool(min(lopo_pub) > 0),
            "top5_most_influential_groups": infl[:5],
        },
    }


def _build_cohorts():
    ev30 = json.load(open(EVAL_N30_PATH, encoding="utf-8"))
    ev100 = json.load(open(EVAL_N100_PATH, encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev30 if x.get("doi")}
    f_red = {p.reduced for x in ev30 if (p := try_parse(x["target"])[0]) is not None}
    dev_dois_base = f_dois | {str(x.get("doi") or "").strip().lower() for x in ev100 if x.get("doi")}

    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)
    all_test = [records[int(i)] for i in test_idx]
    bulk_pool = [r for r in all_test if r["method_family"] == "bulk_solid_state" and r["precursor_names"]]
    tf_pool = [r for r in all_test if r["method_family"] != "bulk_solid_state" and r["precursor_names"]]

    gt_lookup = defaultdict(list)
    for r in all_test:
        if r["precursor_names"]:
            cs = _canon_set(r["precursor_names"])
            if cs:
                gt_lookup[(r["method_family"], r["reduced_target"])].append(cs)

    def _enrich(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            out.append({
                **r,
                "doi_clean": str(r.get("group_key") or "").strip().lower(),
                "gt_precs_list": gt_lookup[(r["method_family"], r["reduced_target"])] or [_canon_set(r["precursor_names"])],
            })
        return out

    rng77 = np.random.default_rng(77)
    strat_220 = _enrich([bulk_pool[int(i)] for i in rng77.choice(len(bulk_pool), size=120, replace=False)] + tf_pool[:100])

    rng42 = np.random.default_rng(42)
    nat_220 = _enrich([all_test[int(i)] for i in rng42.choice(len(all_test), size=220, replace=False)])

    # External 2021-2024 cohort excluding ALL train/val AND ALL development benchmark DOIs
    strat_dois = {it["doi_clean"] for it in strat_220 if "/" in it["doi_clean"]}
    all_dev_dois = dev_dois_base | strat_dois

    trv_idx = np.concatenate([train_idx, val_idx])
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in trv_idx if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in trv_idx}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in trv_idx}

    rdf = pd.read_parquet(REC_PATH, columns=["record_id", "doi", "target", "precursors", "max_heating_T_C", "atmosphere_at_max_T", "year"])
    future = rdf[(rdf["year"] >= 2021) & (rdf["year"] <= 2024)].dropna(subset=["target"])

    ext_137, seen_red = [], set()
    for row in future.to_dict("records"):
        doi = str(row.get("doi") or "").strip().lower()
        tgt = str(row["target"]).strip()
        pt, _ = try_parse(tgt)
        if pt is None or pt.reduced in seen_red:
            continue
        if (doi and doi in trv_dois) or (pt.reduced in trv_red) or (_chemsys(tgt) in trv_cs) or (pt.reduced in f_red):
            continue
        if doi and doi in all_dev_dois:
            continue
        rp = row.get("precursors")
        pr = [str(x) for x in list(rp)] if rp is not None and len(rp) > 0 else []
        if not pr:
            continue
        seen_red.add(pt.reduced)
        ext_137.append({
            "process_id": f"SS_{row['record_id']}",
            "group_key": doi or pt.reduced,
            "doi_clean": doi or pt.reduced,
            "source_database": "DatasetB",
            "target_material": tgt,
            "reduced_target": pt.reduced,
            "product_form": "bulk_powder",
            "method_family": "bulk_solid_state",
            "primary_temperature_C": float(row["max_heating_T_C"]) if pd.notna(row.get("max_heating_T_C")) else None,
            "atmosphere_kind": str(row.get("atmosphere_at_max_T") or "air"),
            "precursor_names": pr,
            "gt_precs_list": [_canon_set(pr)],
        })
        if len(ext_137) >= 150:
            break

    return strat_220, nat_220, ext_137, all_dev_dois


def _eval_cohort(
    label: str,
    items: list[dict[str, Any]],
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    elem_sel: ElementSelectorModel,
    qxgb_T: QuantileXGB,
    atm_xgb: xgb.XGBClassifier,
    atm_cls: list[str],
) -> dict[str, Any]:
    t0 = time.time()
    arms = ("PF_Matched", "A_Agn_NoRec_Rank1", "B_Agn_Rec_Rerank", "C0_Cond_NoRec_Rank1", "C_Cond_Rec_Rank1", "D_ProcessFirst")
    res: dict[str, dict[str, list[float] | Counter]] = {
        k: {"top1": [], "strict": [], "adm": [], "old_flag_adm": [], "statuses": Counter()}
        for k in arms
    }
    res["PF_Matched"]["m_ok"] = []
    res["D_ProcessFirst"]["m_ok"] = []

    def _record(arm_key: str, method: str, rep: Any, gt_precs: list[set[str]]) -> None:
        st = _final_status_from_rep(method, rep)
        res[arm_key]["statuses"][st] += 1
        strict = 1.0 if st == "RECOMMENDED" else 0.0
        adm = 1.0 if st in ("RECOMMENDED", "CONDITIONAL_RECOMMENDATION") else 0.0
        old_adm = 1.0 if (rep is not None and (getattr(rep, "accepted", False) or getattr(rep, "conditionally_accepted", False))) else 0.0
        t1 = 1.0 if (rep is not None and any(_canon_set(rep.effective_precursors) == g for g in gt_precs)) else 0.0
        res[arm_key]["strict"].append(strict)
        res[arm_key]["adm"].append(adm)
        res[arm_key]["old_flag_adm"].append(old_adm)
        res[arm_key]["top1"].append(t1)

    for idx, it in enumerate(items, 1):
        if idx == 1 or idx % 50 == 0 or idx == len(items):
            log.info("  [%s] %d/%d (%.1fs)", label, idx, len(items), time.time() - t0)
        tgt = str(it["target_material"])
        mf_true = str(it["method_family"])
        form_ctx = str(it.get("product_form") or "unknown")
        form_canon = canonicalize_product_form(form_ctx)
        atm_ctx = it.get("atmosphere_kind") if mf_true != NOMADMethodFamily.BULK_SOLID_STATE.value else None
        p_ctx = it.get("growth_pressure_mtorr")
        gt_precs = it["gt_precs_list"]

        # 1. PrecursorFirst Matched (ElementSelector + QuantileXGB T + Atmosphere XGB)
        try:
            pf_p = list(elem_sel.predict(tgt, k=1).candidates[0].precursors)
            xr = reaction_features(tgt, tuple(pf_p)).reshape(1, -1)
            pf_t = float(qxgb_T.predict_raw(xr)[0][0, 1])
            pf_atm = atm_cls[int(np.argmax(atm_xgb.predict_proba(xr)[0]))]
            rep_pf = build_process_physical_representation(tgt, pf_p, "bulk_solid_state", pf_t, 360.0, atmosphere_kind=pf_atm)
        except Exception:
            rep_pf = None
        _record("PF_Matched", "bulk_solid_state", rep_pf, gt_precs)
        res["PF_Matched"]["m_ok"].append(1.0 if mf_true == "bulk_solid_state" else 0.0)

        # Stage 1 with constraint propagation matching ProcessFirstSynthesisPlanner
        elig = check_domain_eligibility(desired_product_form=form_canon)
        if not elig.eligible:
            for k in ("A_Agn_NoRec_Rank1", "B_Agn_Rec_Rerank", "C0_Cond_NoRec_Rank1", "C_Cond_Rec_Rank1", "D_ProcessFirst"):
                res[k]["statuses"]["OUT_OF_DOMAIN_ABSTAINED"] += 1
                res[k]["strict"].append(0.0); res[k]["adm"].append(0.0); res[k]["old_flag_adm"].append(0.0); res[k]["top1"].append(0.0)
            res["D_ProcessFirst"]["m_ok"].append(0.0)
            continue

        p1 = proc_pred.predict(tgt, desired_product_form=form_canon, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
        routed_m, _ = _propagate_constraints_to_stage1(p1, form_canon, None, p_ctx, atm_ctx, None, None)
        if routed_m != p1.method_family:
            p1 = proc_pred.predict(tgt, desired_product_form=form_canon, override_method_family=routed_m, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
        eff_m = p1.method_family
        p_eval = p_ctx if p_ctx is not None else p1.growth_pressure_mtorr
        atm_eval = atm_ctx if atm_ctx is not None else p1.atmosphere_kind
        res["D_ProcessFirst"]["m_ok"].append(1.0 if eff_m == mf_true else 0.0)

        # Agnostic beam (k=32): Arm A needs rank-1 without recovery; Arm B needs full pool with recovery + rerank
        ag_c = agn_sel.predict_sets(tgt, eff_m, None, None, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, atmosphere_kind=atm_eval)
        rep_A = build_process_physical_representation(tgt, list(ag_c[0].precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, pressure_mtorr=p_eval, atmosphere_kind=atm_eval, stage1_pred=p1, allow_conservation_recovery=False) if ag_c else None
        ag_r1 = [build_process_physical_representation(tgt, list(c.precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, pressure_mtorr=p_eval, atmosphere_kind=atm_eval, stage1_pred=p1, allow_conservation_recovery=True) for c in ag_c]
        rep_B = max(zip(ag_c, ag_r1), key=lambda cr: ((2 if cr[1].accepted else (1 if cr[1].conditionally_accepted else 0)), cr[0].log_prob + cr[1].physics_score))[1] if ag_r1 else None
        _record("A_Agn_NoRec_Rank1", eff_m, rep_A, gt_precs)
        _record("B_Agn_Rec_Rerank", eff_m, rep_B, gt_precs)

        # Conditioned beam (k=32): Arm C0 (rank-1 no rec), Arm C (rank-1 with rec), Arm D (full pool with rec + rerank)
        co_c = cond_sel.predict_sets(tgt, eff_m, p1.primary_temperature_C, p_eval, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, atmosphere_kind=atm_eval)
        rep_C0 = build_process_physical_representation(tgt, list(co_c[0].precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, pressure_mtorr=p_eval, atmosphere_kind=atm_eval, stage1_pred=p1, allow_conservation_recovery=False) if co_c else None
        co_r1 = [build_process_physical_representation(tgt, list(c.precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, pressure_mtorr=p_eval, atmosphere_kind=atm_eval, stage1_pred=p1, allow_conservation_recovery=True) for c in co_c]
        rep_C = co_r1[0] if co_r1 else None
        rep_D = max(zip(co_c, co_r1), key=lambda cr: ((2 if cr[1].accepted else (1 if cr[1].conditionally_accepted else 0)), cr[0].log_prob + cr[1].physics_score))[1] if co_r1 else None
        _record("C0_Cond_NoRec_Rank1", eff_m, rep_C0, gt_precs)
        _record("C_Cond_Rec_Rank1", eff_m, rep_C, gt_precs)
        _record("D_ProcessFirst", eff_m, rep_D, gt_precs)

    return res


def _analyze_cohort(
    cohort_name: str,
    res: dict[str, Any],
    clusters: list[str],
    include_method_acc: bool = True,
) -> dict[str, Any]:
    arm_summary = {}
    for arm_k, d in res.items():
        arm_summary[arm_k] = {
            "n_targets": len(d["adm"]),
            "precursor_top1_exact": round(float(np.mean(d["top1"])), 4),
            "strict_recommendation_rate": round(float(np.mean(d["strict"])), 4),
            "combined_admissibility_rate": round(float(np.mean(d["adm"])), 4),
            "legacy_flag_admissibility_rate": round(float(np.mean(d["old_flag_adm"])), 4),
            "exploratory_tier3_excluded_count": int(d["statuses"].get("EXPLORATORY_PROPOSAL_ONLY", 0)),
            "status_breakdown": dict(d["statuses"]),
            **({"method_accuracy": round(float(np.mean(d["m_ok"])), 4)} if "m_ok" in d else {}),
        }

    comparators = [
        ("D_vs_PF_Matched", "PF_Matched", "D_ProcessFirst"),
        ("D_vs_A_Agn_NoRec_Rank1", "A_Agn_NoRec_Rank1", "D_ProcessFirst"),
        ("D_vs_C0_Cond_NoRec_Rank1", "C0_Cond_NoRec_Rank1", "D_ProcessFirst"),
        ("D_vs_C_Cond_Rec_Rank1", "C_Cond_Rec_Rank1", "D_ProcessFirst"),
        ("D_vs_B_Agn_Rec_Rerank", "B_Agn_Rec_Rerank", "D_ProcessFirst"),
    ]

    comparisons_by_metric: dict[str, list[dict[str, Any]]] = {
        "combined_admissibility": [],
        "strict_recommendation": [],
        "precursor_top1_exact": [],
    }
    raw_ps = []
    ordered_entries = []
    for metric_key, vec_key in (
        ("combined_admissibility", "adm"),
        ("strict_recommendation", "strict"),
        ("precursor_top1_exact", "top1"),
    ):
        for comp_name, a_arm, b_arm in comparators:
            entry = _cluster_metrics(res[a_arm][vec_key], res[b_arm][vec_key], clusters, f"{comp_name}__{metric_key}")
            comparisons_by_metric[metric_key].append(entry)
            raw_ps.append(entry["record_weighted"]["mcnemar_p_raw"])
            ordered_entries.append(entry)

    if include_method_acc:
        m_entry = _cluster_metrics(res["PF_Matched"]["m_ok"], res["D_ProcessFirst"]["m_ok"], clusters, "D_vs_PF_Matched__method_accuracy")
        comparisons_by_metric["method_accuracy"] = [m_entry]
        raw_ps.append(m_entry["record_weighted"]["mcnemar_p_raw"])
        ordered_entries.append(m_entry)

    holm_ps = _holm(raw_ps)
    for e, hp in zip(ordered_entries, holm_ps):
        e["record_weighted"]["mcnemar_p_holm_within_cohort"] = hp

    return {
        "cohort": cohort_name,
        "n_targets": len(clusters),
        "n_unique_clusters": len(set(clusters)),
        "arm_rates_r02_taxonomy": arm_summary,
        "paired_clustered_comparisons": comparisons_by_metric,
    }


def _write_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# F01 — Final Publication-Level Statistical Analysis",
        "",
        f"> Frozen build & resources: [phase1_frozen_manifest.json]({MANIFEST_PATH.name})",
        f"> Bootstrap resamples: `{doc['bootstrap_resamples']}` (`seed=42`); final `R02` taxonomy excludes Tier-3 `EXPLORATORY_PROPOSAL_ONLY` from `combined_admissibility` and `strict_recommendation`.",
        "",
        "## 1. Per-Cohort Endpoint Summary (`ProcessFirst D` vs Key Comparators)",
        "",
        "| Cohort (`N`, Clusters `G`) | Arm | Precursor Top-1 | Strict (`RECOMMENDED`) | Combined Adm (`REC \\| COND`) | Tier-3 Excl. |",
        "|---|---|---|---|---|---|",
    ]
    for ck in (
        "cohort_A1_Stratified_N220_granular_DOI",
        "cohort_C_Natural_Uniform_N220_DOI",
        "cohort_B_Cleaned_External_N137_DOI",
    ):
        c = doc["cohorts"][ck]
        for arm in ("PF_Matched", "A_Agn_NoRec_Rank1", "C_Cond_Rec_Rank1", "B_Agn_Rec_Rerank", "D_ProcessFirst"):
            s = c["arm_rates_r02_taxonomy"][arm]
            lines.append(
                f"| `{c['cohort']}` (`N={c['n_targets']}`, `G={c['n_unique_clusters']}`) | `{arm}` | `{s['precursor_top1_exact']:.4f}` | `{s['strict_recommendation_rate']:.4f}` | `{s['combined_admissibility_rate']:.4f}` | `{s['exploratory_tier3_excluded_count']}` |"
            )

    lines.extend([
        "",
        "## 2. Separate Paired Comparisons (`ProcessFirst D` minus `PrecursorFirst_Matched` & `Arm A`): Record-Weighted, Publication-Weighted, 10,000-Resample DOI-Clustered Bootstrap CIs, & LOPO Ranges",
        "",
        "| Cohort | Metric | Contrast | Rec Δ (95% DOI Boot CI) | Pub Δ (95% DOI Boot CI) | LOPO Rec `[min, med, max]` | LOPO Pub `[min, max]` | McNemar $p_{\\text{holm}}$ | Cluster Wilcoxon $p$ |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for ck in (
        "cohort_A1_Stratified_N220_granular_DOI",
        "cohort_A2_Stratified_N220_HTEM_Facility_Collapsed",
        "cohort_C_Natural_Uniform_N220_DOI",
        "cohort_B_Cleaned_External_N137_DOI",
    ):
        c = doc["cohorts"][ck]
        for mkey in ("combined_admissibility", "strict_recommendation", "precursor_top1_exact"):
            for entry in c["paired_clustered_comparisons"][mkey]:
                if not (entry["comparison"].startswith("D_vs_PF_Matched") or entry["comparison"].startswith("D_vs_A_")):
                    continue
                rw = entry["record_weighted"]
                pw = entry["publication_weighted"]
                lp = entry["leave_one_publication_out_sensitivity"]
                lines.append(
                    f"| `{ck}` | `{mkey}` | `{entry['comparison'].split('__')[0]}` | `{rw['delta_B_minus_A']:+.4f}` `{rw['doi_clustered_bootstrap_95ci']}` | `{pw['delta_B_minus_A']:+.4f}` `{pw['doi_clustered_bootstrap_95ci']}` | `[{lp['rec_delta_min']:+.4f}, {lp['rec_delta_median']:+.4f}, {lp['rec_delta_max']:+.4f}]` | `[{lp['pub_delta_min']:+.4f}, {lp['pub_delta_max']:+.4f}]` | `{rw['mcnemar_p_holm_within_cohort']:.3e}` | `{pw['cluster_wilcoxon_p']:.3e}` |"
                )
    return "\n".join(lines) + "\n"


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

    strat_220, nat_220, ext_137, all_dev_dois = _build_cohorts()
    log.info("Evaluating Strat_N220=%d, Nat_N220=%d, Cleaned_Ext_N=%d...", len(strat_220), len(nat_220), len(ext_137))

    res_strat = _eval_cohort("Stratified_N220", strat_220, proc_pred, cond_sel, agn_sel, elem_sel, qxgb_T, atm_xgb, atm_cls)
    res_nat = _eval_cohort("Natural_Uniform_N220", nat_220, proc_pred, cond_sel, agn_sel, elem_sel, qxgb_T, atm_xgb, atm_cls)
    res_ext = _eval_cohort("Cleaned_External_N137", ext_137, proc_pred, cond_sel, agn_sel, elem_sel, qxgb_T, atm_xgb, atm_cls)

    cl_strat_gran = [str(it["group_key"]).strip().lower() for it in strat_220]
    cl_strat_htem = [
        ("HTEM_FACILITY_ALL_100" if it.get("source_database") == "HTEM" else str(it["group_key"]).strip().lower())
        for it in strat_220
    ]
    cl_nat = [str(it["group_key"]).strip().lower() for it in nat_220]
    cl_ext = [str(it["group_key"]).strip().lower() for it in ext_137]

    doc = {
        "execution_time_s": round(time.time() - t0, 2),
        "bootstrap_resamples": N_BOOT,
        "taxonomy_rule": "R02 final taxonomy: strict=RECOMMENDED; combined_admissibility=RECOMMENDED|CONDITIONAL_RECOMMENDATION; Tier-3 EXPLORATORY_PROPOSAL_ONLY excluded from admissibility.",
        "dev_doi_exclusion_count": len(all_dev_dois),
        "cohorts": {
            "cohort_A1_Stratified_N220_granular_DOI": _analyze_cohort("Stratified_N220_GranularDOI", res_strat, cl_strat_gran, include_method_acc=True),
            "cohort_A2_Stratified_N220_HTEM_Facility_Collapsed": _analyze_cohort("Stratified_N220_HTEM_Collapsed", res_strat, cl_strat_htem, include_method_acc=True),
            "cohort_C_Natural_Uniform_N220_DOI": _analyze_cohort("Natural_Uniform_N220", res_nat, cl_nat, include_method_acc=True),
            "cohort_B_Cleaned_External_N137_DOI": _analyze_cohort("Cleaned_External_N137", res_ext, cl_ext, include_method_acc=False),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    OUT_MD.write_text(_write_markdown(doc), encoding="utf-8")
    log.info("F01 complete in %.2fs -> %s & %s", time.time() - t0, OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
