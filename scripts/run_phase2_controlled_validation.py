"""Phase 2 — Controlled Architectural Validation (T07 through T12) on Frozen Phase 1 Baseline:
  - T07: Controlled 2 x 2 architectural ablation (A: NoCond/NoRerank, B: NoCond/Rerank,
         C: Cond/NoRerank, D: Cond/Rerank) with identical candidate budgets (k=32, beam=32,
         per_element_top=12), identical Stage 1 context, & identical Stage 3 evaluator, on
         BOTH Stratified N=220 and Disjoint External Temporal Bulk N=150.
  - T08: Generation vs ranking separation: Strict & Admissible @Rank1, @K=5, 10, 32.
  - T09: Candidate search fairness audit (beam width, budgets, dedup list sizes, constraints).
  - T10: Shared-vocabulary comparison (1,890 vs 1,951: intersection, test-ref coverage,
         and controlled performance on jointly representable subset V_inter).
  - T11: Direct physical evaluation of actual published reference routes & error attribution.
  - T12: Complete mutually-exclusive outcome breakdown (strict, conditional, exploratory,
         blocked, out-of-domain, no-proposal; sums to 100% of N).

Outputs:
  - reports/validation/phase2_controlled_validation.json
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest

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
    ProcessPrecursorCandidate,
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.operating_domain import METHOD_DOMAIN_SPEC, check_domain_eligibility
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("phase2_validation")

CKPT_PF = CHECKPOINT_DIR / "process_first"
CKPT_MATCHED = CHECKPOINT_DIR / "matched_partition"
REC_PATH = PROCESSED_DIR / "records.parquet"
OUT_JSON = REPORTS_DIR / "validation" / "phase2_controlled_validation.json"

SEARCH_K = 32
SEARCH_BEAM = 32
SEARCH_PER_EL = 12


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


def _canon_token(p: str) -> str:
    cp = canonicalize_process_precursor(str(p)) or str(p)
    parsed, _ = try_parse(cp)
    return parsed.reduced if parsed else cp


def _mcnemar(a_vec: list[bool], b_vec: list[bool]) -> dict[str, Any]:
    a = np.asarray(a_vec, dtype=bool)
    b = np.asarray(b_vec, dtype=bool)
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


def _classify_outcome(status: str, best: dict[str, Any] | None, method: str | None) -> str:
    if status in ("OUT_OF_DOMAIN_ABSTAINED", "NO_COMPATIBLE_EQUIPMENT"):
        return "out_of_domain_abstained"
    if best is None:
        return "no_proposal"
    domain_tier = METHOD_DOMAIN_SPEC.get(str(method), {}).get("tier", "TIER_3_EXPLORATORY_ONLY")
    if domain_tier == "TIER_3_EXPLORATORY_ONLY" or status == "EXPLORATORY_PROPOSAL_ONLY":
        return "exploratory_tier3"
    if best["accepted"]:
        return "strict_accepted"
    if best["conditionally_accepted"]:
        return "conditional_accepted"
    return "blocked_physical_gate"


def _evaluate_candidate_list(
    target: str,
    cands: list[tuple[list[str], float]],  # [(precursors, log_prob), ...] sorted best neural first
    method: str,
    proc_pred: Any,
    p_eval: float | None,
    atm_eval: str,
    gt_prec_sets: list[set[str]],
    rerank: bool,
) -> dict[str, Any]:
    """Evaluate an IDENTICAL candidate list without reranking (rank 1) OR with physical reranking."""
    if not cands:
        return {
            "n_cands": 0,
            "outcome": "no_proposal",
            "strict": False,
            "admissible": False,
            "top1_match": False,
            "any_strict_k": {5: False, 10: False, 32: False},
            "any_adm_k": {5: False, 10: False, 32: False},
        }

    evals = []
    limit = len(cands) if rerank else 1
    # Always evaluate full list if tracking generation reachability @5/@10/@32 (passed once externally, or compute all)
    for precs, lp in cands:
        rep = build_process_physical_representation(
            target=target,
            precursors=precs,
            method_family=method,
            T_C=proc_pred.primary_temperature_C,
            duration_min=proc_pred.primary_duration_min,
            pressure_mtorr=p_eval,
            atmosphere_kind=atm_eval,
            stage1_pred=proc_pred,
            allow_conservation_recovery=rerank,
        )
        evals.append({
            "precursors": rep.effective_precursors,
            "neural_lp": float(lp),
            "combined_score": float(lp + rep.physics_score),
            "accepted": bool(rep.accepted),
            "conditionally_accepted": bool(rep.conditionally_accepted),
            "rejection_reasons": list(rep.rejection_reasons),
        })

    # Generation reachability across the neural list at K=5, 10, 32
    any_strict_k = {k: any(e["accepted"] for e in evals[:k]) for k in (5, 10, 32)}
    any_adm_k = {k: any(e["accepted"] or e["conditionally_accepted"] for e in evals[:k]) for k in (5, 10, 32)}

    if rerank:
        chosen = max(
            evals,
            key=lambda e: (2 if e["accepted"] else (1 if e["conditionally_accepted"] else 0), e["combined_score"]),
        )
    else:
        chosen = evals[0]

    domain_tier = METHOD_DOMAIN_SPEC.get(method, {}).get("tier", "TIER_3_EXPLORATORY_ONLY")
    if domain_tier == "TIER_3_EXPLORATORY_ONLY":
        status = "EXPLORATORY_PROPOSAL_ONLY"
    elif chosen["accepted"]:
        status = "RECOMMENDED"
    elif chosen["conditionally_accepted"]:
        status = "CONDITIONAL_RECOMMENDATION"
    else:
        status = "GUARD_BLOCKED"

    return {
        "n_cands": len(cands),
        "outcome": _classify_outcome(status, chosen, method),
        "strict": bool(chosen["accepted"]),
        "admissible": bool(chosen["accepted"] or chosen["conditionally_accepted"]),
        "top1_match": any(_canon_set(chosen["precursors"]) == g for g in gt_prec_sets) if gt_prec_sets else False,
        "any_strict_k": any_strict_k,
        "any_adm_k": any_adm_k,
        "evals": evals,
    }


def _evaluate_pair_from_evaluated_pool(
    evals: list[dict[str, Any]],
    method: str,
    gt_prec_sets: list[set[str]],
    rerank: bool,
) -> dict[str, Any]:
    """Select either raw rank 1 (A/C) or physically reranked (B/D) from the IDENTICAL evaluated pool."""
    if not evals:
        return {
            "n_cands": 0,
            "outcome": "no_proposal",
            "strict": False,
            "admissible": False,
            "top1_match": False,
            "any_strict_k": {1: False, 5: False, 10: False, 32: False},
            "any_adm_k": {1: False, 5: False, 10: False, 32: False},
        }
    if rerank:
        chosen = max(
            evals,
            key=lambda e: (2 if e["accepted"] else (1 if e["conditionally_accepted"] else 0), e["combined_score"]),
        )
    else:
        chosen = evals[0]

    domain_tier = METHOD_DOMAIN_SPEC.get(method, {}).get("tier", "TIER_3_EXPLORATORY_ONLY")
    if domain_tier == "TIER_3_EXPLORATORY_ONLY":
        status = "EXPLORATORY_PROPOSAL_ONLY"
    elif chosen["accepted"]:
        status = "RECOMMENDED"
    elif chosen["conditionally_accepted"]:
        status = "CONDITIONAL_RECOMMENDATION"
    else:
        status = "GUARD_BLOCKED"

    return {
        "n_cands": len(evals),
        "outcome": _classify_outcome(status, chosen, method),
        "strict": bool(chosen["accepted"]),
        "admissible": bool(chosen["accepted"] or chosen["conditionally_accepted"]),
        "top1_match": any(_canon_set(chosen["precursors"]) == g for g in gt_prec_sets) if gt_prec_sets else False,
        "any_strict_k": {k: any(e["accepted"] for e in evals[:k]) for k in (1, 5, 10, 32)},
        "any_adm_k": {k: any(e["accepted"] or e["conditionally_accepted"] for e in evals[:k]) for k in (1, 5, 10, 32)},
    }


def _evaluate_benchmark_2x2(
    name: str,
    items: list[dict[str, Any]],
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    elem_sel: ElementSelectorModel,
) -> dict[str, Any]:
    log.info("Running controlled 2x2 + generation/ranking + outcome audit on %s (N=%d)...", name, len(items))
    pools = ("PF_ElemSel", "Agnostic_1951", "ProcessCond_1951")
    cand_counts: dict[str, list[int]] = {p: [] for p in pools}
    pool_oracle_strict: dict[str, dict[int, list[bool]]] = {p: {1: [], 5: [], 10: [], 32: []} for p in pools}
    pool_oracle_adm: dict[str, dict[int, list[bool]]] = {p: {1: [], 5: [], 10: [], 32: []} for p in pools}

    archs = ("PF_Raw", "PF_Rerank", "A_NoCond_NoRerank", "B_NoCond_Rerank", "C_Cond_NoRerank", "D_ProcessFirst")
    res_strict: dict[str, list[bool]] = {a: [] for a in archs}
    res_adm: dict[str, list[bool]] = {a: [] for a in archs}
    res_top1: dict[str, list[bool]] = {a: [] for a in archs}
    res_outcomes: dict[str, Counter] = {a: Counter() for a in archs}
    method_match: list[bool] = []

    for it in items:
        tgt = str(it["target_material"])
        form_ctx = str(it.get("product_form") or "unknown")
        mf_true = str(it.get("method_family") or "bulk_solid_state")
        gt_precs = it["gt_precs_list"]
        atm_ctx = it.get("atmosphere_kind") if mf_true != NOMADMethodFamily.BULK_SOLID_STATE.value else None
        p_ctx = it.get("growth_pressure_mtorr")

        # Identical Stage 1 process state across A, B, C, D, and PF_Rerank
        form_canon = canonicalize_product_form(form_ctx)
        elig = check_domain_eligibility(desired_product_form=form_canon)
        if not elig.eligible:
            for a in archs:
                res_strict[a].append(False); res_adm[a].append(False); res_top1[a].append(False)
                res_outcomes[a]["out_of_domain_abstained"] += 1
            continue

        p1 = proc_pred.predict(tgt, desired_product_form=form_canon, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
        routed_m, _ = _propagate_constraints_to_stage1(p1, form_canon, None, p_ctx, atm_ctx, None, None)
        if routed_m != p1.method_family:
            p1 = proc_pred.predict(tgt, desired_product_form=form_canon, override_method_family=routed_m, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
        eff_m = p1.method_family
        p_eval = p_ctx if p_ctx is not None else p1.growth_pressure_mtorr
        atm_eval = atm_ctx if atm_ctx is not None else p1.atmosphere_kind
        method_match.append(eff_m == mf_true)

        # 1. PrecursorFirst ElementSelector (k=32, beam=32, per_element_top=12)
        pf_pred = elem_sel.predict(tgt, k=SEARCH_K, beam=SEARCH_BEAM, per_element_top=SEARCH_PER_EL)
        pf_cands = [(list(c.precursors), float(c.score) / max(len(c.precursors), 1)) for c in pf_pred.candidates]
        cand_counts["PF_ElemSel"].append(len(pf_cands))
        # PF_Raw vs PF_Rerank: evaluate exact same pool with length-normalized score cleanly separated
        evals_pf_no_rec, evals_pf_rec = [], []
        for precs, lp in pf_cands:
            r0 = build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=False)
            r1 = build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=True)
            evals_pf_no_rec.append({"precursors": r0.effective_precursors, "combined_score": lp + r0.physics_score, "accepted": r0.accepted, "conditionally_accepted": r0.conditionally_accepted})
            evals_pf_rec.append({"precursors": r1.effective_precursors, "combined_score": lp + r1.physics_score, "accepted": r1.accepted, "conditionally_accepted": r1.conditionally_accepted})
        o_pf_raw = _evaluate_pair_from_evaluated_pool(evals_pf_no_rec, eff_m, gt_precs, rerank=False)
        o_pf_rer = _evaluate_pair_from_evaluated_pool(evals_pf_rec, eff_m, gt_precs, rerank=True)
        for k in (1, 5, 10, 32):
            pool_oracle_strict["PF_ElemSel"][k].append(o_pf_raw["any_strict_k"][k])
            pool_oracle_adm["PF_ElemSel"][k].append(o_pf_raw["any_adm_k"][k])

        # 2. MethodAgnostic 1951 (k=32, beam=32, per_element_top=12) -> identical list for A and B
        ag_cands_obj = agn_sel.predict_sets(tgt, eff_m, None, None, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, atmosphere_kind=atm_eval)
        ag_cands = [(list(c.precursors), float(c.log_prob)) for c in ag_cands_obj]
        cand_counts["Agnostic_1951"].append(len(ag_cands))
        evals_ag_no_rec, evals_ag_rec = [], []
        for precs, lp in ag_cands:
            r0 = build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=False)
            r1 = build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=True)
            evals_ag_no_rec.append({"precursors": r0.effective_precursors, "combined_score": lp + r0.physics_score, "accepted": r0.accepted, "conditionally_accepted": r0.conditionally_accepted})
            evals_ag_rec.append({"precursors": r1.effective_precursors, "combined_score": lp + r1.physics_score, "accepted": r1.accepted, "conditionally_accepted": r1.conditionally_accepted})
        o_A = _evaluate_pair_from_evaluated_pool(evals_ag_no_rec, eff_m, gt_precs, rerank=False)
        o_B = _evaluate_pair_from_evaluated_pool(evals_ag_rec, eff_m, gt_precs, rerank=True)
        for k in (1, 5, 10, 32):
            pool_oracle_strict["Agnostic_1951"][k].append(o_A["any_strict_k"][k])
            pool_oracle_adm["Agnostic_1951"][k].append(o_A["any_adm_k"][k])

        # 3. ProcessConditioned 1951 (k=32, beam=32, per_element_top=12) -> identical list for C and D
        co_cands_obj = cond_sel.predict_sets(tgt, eff_m, p1.primary_temperature_C, p_eval, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, atmosphere_kind=atm_eval)
        co_cands = [(list(c.precursors), float(c.log_prob)) for c in co_cands_obj]
        cand_counts["ProcessCond_1951"].append(len(co_cands))
        evals_co_no_rec, evals_co_rec = [], []
        for precs, lp in co_cands:
            r0 = build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=False)
            r1 = build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=True)
            evals_co_no_rec.append({"precursors": r0.effective_precursors, "combined_score": lp + r0.physics_score, "accepted": r0.accepted, "conditionally_accepted": r0.conditionally_accepted})
            evals_co_rec.append({"precursors": r1.effective_precursors, "combined_score": lp + r1.physics_score, "accepted": r1.accepted, "conditionally_accepted": r1.conditionally_accepted})
        o_C = _evaluate_pair_from_evaluated_pool(evals_co_no_rec, eff_m, gt_precs, rerank=False)
        o_D = _evaluate_pair_from_evaluated_pool(evals_co_rec, eff_m, gt_precs, rerank=True)
        for k in (1, 5, 10, 32):
            pool_oracle_strict["ProcessCond_1951"][k].append(o_C["any_strict_k"][k])
            pool_oracle_adm["ProcessCond_1951"][k].append(o_C["any_adm_k"][k])

        for arch, res_obj in (
            ("PF_Raw", o_pf_raw),
            ("PF_Rerank", o_pf_rer),
            ("A_NoCond_NoRerank", o_A),
            ("B_NoCond_Rerank", o_B),
            ("C_Cond_NoRerank", o_C),
            ("D_ProcessFirst", o_D),
        ):
            res_strict[arch].append(res_obj["strict"])
            res_adm[arch].append(res_obj["admissible"])
            res_top1[arch].append(res_obj["top1_match"])
            res_outcomes[arch][res_obj["outcome"]] += 1

    # Verify mutually exclusive outcome sums == len(items)
    n_tot = len(items)
    outcomes_full = {}
    for a in archs:
        c = res_outcomes[a]
        buckets = {
            "strict_accepted": int(c["strict_accepted"]),
            "conditional_accepted": int(c["conditional_accepted"]),
            "exploratory_tier3": int(c["exploratory_tier3"]),
            "blocked_physical_gate": int(c["blocked_physical_gate"]),
            "out_of_domain_abstained": int(c["out_of_domain_abstained"]),
            "no_proposal": int(c["no_proposal"]),
        }
        assert sum(buckets.values()) == n_tot
        outcomes_full[a] = buckets

    return {
        "n_targets": n_tot,
        "stage1_method_accuracy": round(float(np.mean(method_match)), 4) if method_match else None,
        "ablation_2x2_and_pf_summary": {
            a: {
                "strict_accepted_rate": round(float(np.mean(res_strict[a])), 4),
                "admissible_strict_or_cond_rate": round(float(np.mean(res_adm[a])), 4),
                "precursor_top1_exact": round(float(np.mean(res_top1[a])), 4),
            }
            for a in archs
        },
        "paired_mcnemar_2x2_effects": {
            "D_vs_A__admissible": _mcnemar(res_adm["A_NoCond_NoRerank"], res_adm["D_ProcessFirst"]),
            "D_vs_A__strict": _mcnemar(res_strict["A_NoCond_NoRerank"], res_strict["D_ProcessFirst"]),
            "B_vs_A_rerank_effect_on_Agnostic__admissible": _mcnemar(res_adm["A_NoCond_NoRerank"], res_adm["B_NoCond_Rerank"]),
            "D_vs_C_rerank_effect_on_ProcessCond__admissible": _mcnemar(res_adm["C_Cond_NoRerank"], res_adm["D_ProcessFirst"]),
            "C_vs_A_conditioning_effect_at_rank1__admissible": _mcnemar(res_adm["A_NoCond_NoRerank"], res_adm["C_Cond_NoRerank"]),
            "D_vs_B_conditioning_effect_after_rerank__admissible": _mcnemar(res_adm["B_NoCond_Rerank"], res_adm["D_ProcessFirst"]),
        },
        "T08_generation_vs_ranking": {
            p: {
                "strict_oracle_at_K": {f"K={k}": round(float(np.mean(pool_oracle_strict[p][k])), 4) for k in (1, 5, 10, 32)},
                "admissible_oracle_at_K": {f"K={k}": round(float(np.mean(pool_oracle_adm[p][k])), 4) for k in (1, 5, 10, 32)},
            }
            for p in pools
        },
        "T09_candidate_count_stats": {
            p: {
                "mean": round(float(np.mean(cand_counts[p])), 2),
                "median": round(float(np.median(cand_counts[p])), 1),
                "min": int(min(cand_counts[p])),
                "max": int(max(cand_counts[p])),
                "p25_p75": [round(float(np.percentile(cand_counts[p], 25)), 1), round(float(np.percentile(cand_counts[p], 75)), 1)],
            }
            for p in pools
        },
        "T12_complete_outcome_breakdowns": outcomes_full,
    }


def task_t10_shared_vocab(
    items_220: list[dict[str, Any]],
    items_150: list[dict[str, Any]],
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    elem_sel: ElementSelectorModel,
) -> dict[str, Any]:
    log.info("Running T10 shared-vocabulary comparison (1,890 vs 1,951)...")
    v_1890_raw = list(elem_sel.vocab)
    v_1951_raw = list(cond_sel.vocab)

    map_1890 = {_canon_token(p): p for p in v_1890_raw}
    map_1951 = {_canon_token(p): p for p in v_1951_raw}
    set_1890 = set(map_1890.keys())
    set_1951 = set(map_1951.keys())
    inter_canon = set_1890 & set_1951
    only_1890 = sorted(set_1890 - set_1951)
    only_1951 = sorted(set_1951 - set_1890)

    # Exact string sets for intersection filtering in predict / predict_sets
    shared_raw_1890 = {p for p in v_1890_raw if _canon_token(p) in inter_canon}
    shared_raw_1951 = [p for p in v_1951_raw if _canon_token(p) in inter_canon]

    def _ref_coverage(items: list[dict[str, Any]]) -> dict[str, Any]:
        c1890, c1951, cinter = 0, 0, 0
        joint_items = []
        for it in items:
            if not it["gt_precs_list"]:
                continue
            ok1890 = any(g <= set_1890 for g in it["gt_precs_list"])
            ok1951 = any(g <= set_1951 for g in it["gt_precs_list"])
            okint = any(g <= inter_canon for g in it["gt_precs_list"])
            c1890 += int(ok1890); c1951 += int(ok1951); cinter += int(okint)
            if okint:
                joint_items.append(it)
        n = len(items)
        return {
            "n_targets": n,
            "covered_1890": f"{c1890}/{n} ({round(c1890 / max(n, 1), 4)})",
            "covered_1951": f"{c1951}/{n} ({round(c1951 / max(n, 1), 4)})",
            "covered_intersection": f"{cinter}/{n} ({round(cinter / max(n, 1), 4)})",
            "joint_items": joint_items,
        }

    cov_220 = _ref_coverage(items_220)
    cov_220_bulk = _ref_coverage([it for it in items_220 if it["method_family"] == "bulk_solid_state"])
    cov_220_tf = _ref_coverage([it for it in items_220 if it["method_family"] != "bulk_solid_state"])
    cov_150 = _ref_coverage(items_150)

    def _eval_joint_subset(label: str, sub_items: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub_items:
            return {"n": 0}
        res_s = {k: [] for k in ("PF_Shared_Raw", "PF_Shared_Rerank", "A_Shared_Agn_Raw", "C_Shared_Cond_Raw", "D_Shared_ProcessFirst")}
        res_a = {k: [] for k in res_s}
        res_t1 = {k: [] for k in res_s}
        for it in sub_items:
            tgt = str(it["target_material"])
            form_canon = canonicalize_product_form(str(it.get("product_form") or "unknown"))
            mf_true = str(it.get("method_family") or "bulk_solid_state")
            gt_precs = it["gt_precs_list"]
            atm_ctx = it.get("atmosphere_kind") if mf_true != NOMADMethodFamily.BULK_SOLID_STATE.value else None
            p_ctx = it.get("growth_pressure_mtorr")
            p1 = proc_pred.predict(tgt, desired_product_form=form_canon, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
            routed_m, _ = _propagate_constraints_to_stage1(p1, form_canon, None, p_ctx, atm_ctx, None, None)
            if routed_m != p1.method_family:
                p1 = proc_pred.predict(tgt, desired_product_form=form_canon, override_method_family=routed_m, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
            eff_m = p1.method_family
            p_eval = p_ctx if p_ctx is not None else p1.growth_pressure_mtorr
            atm_eval = atm_ctx if atm_ctx is not None else p1.atmosphere_kind

            # Restrict BOTH generators strictly to shared vocabulary V_1890 ∩ V_1951
            pf_p = elem_sel.predict(tgt, k=SEARCH_K, available=shared_raw_1890, beam=SEARCH_BEAM, per_element_top=SEARCH_PER_EL)
            pf_c = [(list(c.precursors), float(c.score) / max(len(c.precursors), 1)) for c in pf_p.candidates]
            ev_pf0 = [{"precursors": r.effective_precursors, "combined_score": lp + r.physics_score, "accepted": r.accepted, "conditionally_accepted": r.conditionally_accepted}
                      for precs, lp in pf_c for r in [build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=False)]]
            ev_pf1 = [{"precursors": r.effective_precursors, "combined_score": lp + r.physics_score, "accepted": r.accepted, "conditionally_accepted": r.conditionally_accepted}
                      for precs, lp in pf_c for r in [build_process_physical_representation(tgt, precs, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=True)]]

            ag_c = agn_sel.predict_sets(tgt, eff_m, None, None, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, available_precursors=shared_raw_1951, atmosphere_kind=atm_eval)
            ev_ag0 = [{"precursors": r.effective_precursors, "combined_score": float(c.log_prob) + r.physics_score, "accepted": r.accepted, "conditionally_accepted": r.conditionally_accepted}
                      for c in ag_c for r in [build_process_physical_representation(tgt, list(c.precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=False)]]

            co_c = cond_sel.predict_sets(tgt, eff_m, p1.primary_temperature_C, p_eval, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, available_precursors=shared_raw_1951, atmosphere_kind=atm_eval)
            ev_co0 = [{"precursors": r.effective_precursors, "combined_score": float(c.log_prob) + r.physics_score, "accepted": r.accepted, "conditionally_accepted": r.conditionally_accepted}
                      for c in co_c for r in [build_process_physical_representation(tgt, list(c.precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=False)]]
            ev_co1 = [{"precursors": r.effective_precursors, "combined_score": float(c.log_prob) + r.physics_score, "accepted": r.accepted, "conditionally_accepted": r.conditionally_accepted}
                      for c in co_c for r in [build_process_physical_representation(tgt, list(c.precursors), eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, stage1_pred=p1, allow_conservation_recovery=True)]]

            for key, ev_pool, rr in (
                ("PF_Shared_Raw", ev_pf0, False),
                ("PF_Shared_Rerank", ev_pf1, True),
                ("A_Shared_Agn_Raw", ev_ag0, False),
                ("C_Shared_Cond_Raw", ev_co0, False),
                ("D_Shared_ProcessFirst", ev_co1, True),
            ):
                o = _evaluate_pair_from_evaluated_pool(ev_pool, eff_m, gt_precs, rerank=rr)
                res_s[key].append(o["strict"]); res_a[key].append(o["admissible"]); res_t1[key].append(o["top1_match"])

        return {
            "n_jointly_representable": len(sub_items),
            "results": {
                k: {
                    "strict_accepted_rate": round(float(np.mean(res_s[k])), 4),
                    "admissible_rate": round(float(np.mean(res_a[k])), 4),
                    "precursor_top1_exact": round(float(np.mean(res_t1[k])), 4),
                }
                for k in res_s
            },
        }

    return {
        "vocab_sizes_and_overlap": {
            "vocab_1890_raw": len(v_1890_raw),
            "vocab_1890_canonical_unique": len(set_1890),
            "vocab_1951_raw": len(v_1951_raw),
            "vocab_1951_canonical_unique": len(set_1951),
            "canonical_intersection_count": len(inter_canon),
            "raw_1890_mapped_to_intersection": len(shared_raw_1890),
            "raw_1951_mapped_to_intersection": len(shared_raw_1951),
            "only_in_1890_count": len(only_1890),
            "sample_only_in_1890": only_1890[:15],
            "only_in_1951_count": len(only_1951),
            "sample_only_in_1951": only_1951[:15],
        },
        "test_reference_coverage": {
            "N220_overall": {k: v for k, v in cov_220.items() if k != "joint_items"},
            "N220_bulk_120": {k: v for k, v in cov_220_bulk.items() if k != "joint_items"},
            "N220_thin_film_100": {k: v for k, v in cov_220_tf.items() if k != "joint_items"},
            "N150_temporal_bulk": {k: v for k, v in cov_150.items() if k != "joint_items"},
        },
        "jointly_representable_subset_performance": {
            "N220_joint_subset": _eval_joint_subset("N220_joint", cov_220["joint_items"]),
            "N150_joint_subset": _eval_joint_subset("N150_joint", cov_150["joint_items"]),
        },
    }


def task_t11_evaluate_published_reference_routes(
    items_220: list[dict[str, Any]],
    items_150: list[dict[str, Any]],
) -> dict[str, Any]:
    log.info("Running T11 direct evaluation of actual published reference routes...")

    def _audit_ref_pool(label: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        buckets = Counter()
        rej_reason_detail = Counter()
        examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for it in items:
            tgt = str(it["target_material"])
            precs = [str(p) for p in it["raw_gt_precs"]]
            mf = str(it.get("method_family") or "bulk_solid_state")
            t_c = float(it["primary_temperature_C"]) if it.get("primary_temperature_C") is not None and pd.notna(it.get("primary_temperature_C")) else (900.0 if mf == "bulk_solid_state" else 400.0)
            dur = float(it.get("primary_duration_min") or 300.0)
            p_mt = it.get("growth_pressure_mtorr")
            atm = str(it.get("atmosphere_kind") or ("air" if mf == "bulk_solid_state" else "vacuum"))
            sub = it.get("substrate_material")

            rep = build_process_physical_representation(
                target=tgt, precursors=precs, method_family=mf,
                T_C=t_c, duration_min=dur, pressure_mtorr=p_mt, atmosphere_kind=atm,
                substrate_material=sub, allow_conservation_recovery=False,
            )

            if rep.accepted:
                cls = "ACCEPTED_STRICT"
            elif rep.conditionally_accepted:
                cls = "CONDITIONAL_OPEN_SYSTEM_OR_UNSPECIFIED_FLUX"
            else:
                rejs = list(rep.rejection_reasons)
                for r in rejs:
                    rej_reason_detail[r] += 1
                # Separate extraction/annotation gaps vs missing DB vs genuine physical conflict
                if any("ELEMENTAL_CONSERVATION_VIOLATION" in r or "MISSING_SOURCE_ELEMENTS" in r or "UNPARSEABLE" in r or "TRIVIAL_SELF_IDENTITY" in r for r in rejs):
                    cls = "EXTRACTION_OR_ANNOTATION_ARTIFACT"
                elif any("UNBACKED_CHAMBER_ANIONS" in r for r in rejs):
                    # Often HTEM sputtering record had unspecified reactive N2/O2 gas string -> DB/metadata omission vs true conflict
                    cls = "METADATA_OR_ATMOSPHERE_OMISSION"
                elif any("INCOMPATIBLE_" in r or "ATMOSPHERE_REDOX_CONFLICT" in r or "THERMODYNAMICALLY_UNFAVORABLE" in r or "SUB_TAMMANN" in r or "GROWTH_INFEASIBLE" in r or "SUBSTRATE_" in r for r in rejs):
                    cls = "GENUINE_PHYSICAL_RULE_CONFLICT"
                else:
                    cls = "MISSING_DATA_OR_OTHER"

            buckets[cls] += 1
            if cls != "ACCEPTED_STRICT" and len(examples[cls]) < 4:
                examples[cls].append({
                    "target": tgt,
                    "method": mf,
                    "gt_precursors": precs,
                    "T_C": t_c,
                    "atm": atm,
                    "rejection_reasons": list(rep.rejection_reasons),
                    "thermo_tier": rep.thermo_tier,
                })

        return {
            "n_published_recipes": len(items),
            "classification_counts": dict(buckets),
            "raw_rejection_code_counts": dict(rej_reason_detail.most_common()),
            "representative_examples": dict(examples),
        }

    return {
        "N220_stratified_published_refs": _audit_ref_pool("N220", items_220),
        "N150_temporal_bulk_published_refs": _audit_ref_pool("N150", items_150),
    }


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_PF / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_PF / "process_precursor_selector.pt")
    agn_sel = ProcessPrecursorSelector.load(CKPT_PF / "agnostic_precursor_selector.pt")
    elem_sel = ElementSelectorModel.load(CKPT_MATCHED / "element_selector")

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    records, train_idx, val_idx, test_idx = build_unified_training_records(f_dois, f_red)

    # Benchmark 1: Stratified N=220 (120 bulk + 100 thin film)
    rng77 = np.random.default_rng(77)
    bulk_pool = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] == "bulk_solid_state" and records[int(i)]["precursor_names"]]
    tf_pool = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] != "bulk_solid_state" and records[int(i)]["precursor_names"]]
    items_220_raw = [bulk_pool[int(i)] for i in rng77.choice(len(bulk_pool), size=120, replace=False)] + tf_pool[:100]

    gt_lookup = defaultdict(list)
    for r in bulk_pool + tf_pool:
        cs = _canon_set(r["precursor_names"])
        if cs:
            gt_lookup[(r["method_family"], r["reduced_target"])].append(cs)

    items_220 = []
    for r in items_220_raw:
        items_220.append({
            **r,
            "raw_gt_precs": list(r["precursor_names"]),
            "gt_precs_list": gt_lookup[(r["method_family"], r["reduced_target"])] or [_canon_set(r["precursor_names"])],
        })

    # Benchmark 2: Disjoint External Temporal Bulk N=150 (2021-2024)
    trv_idx = np.concatenate([train_idx, val_idx])
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in trv_idx if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in trv_idx}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in trv_idx}

    rdf = pd.read_parquet(REC_PATH, columns=["doi", "target", "precursors", "max_heating_T_C", "atmosphere_at_max_T", "year"])
    future = rdf[(rdf["year"] >= 2021) & (rdf["year"] <= 2024)].dropna(subset=["target"])
    items_150, seen_red = [], set()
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
        items_150.append({
            "target_material": tgt,
            "reduced_target": pt.reduced,
            "product_form": "bulk_powder",
            "method_family": "bulk_solid_state",
            "primary_temperature_C": float(row["max_heating_T_C"]) if pd.notna(row.get("max_heating_T_C")) else None,
            "atmosphere_kind": str(row.get("atmosphere_at_max_T") or "air"),
            "raw_gt_precs": pr,
            "gt_precs_list": [_canon_set(pr)],
        })
        if len(items_150) >= 150:
            break

    res_220 = _evaluate_benchmark_2x2("Stratified_N220", items_220, proc_pred, cond_sel, agn_sel, elem_sel)
    res_150 = _evaluate_benchmark_2x2("Temporal_Disjoint_N150", items_150, proc_pred, cond_sel, agn_sel, elem_sel)

    fairness = {
        "search_budget": {"k": SEARCH_K, "beam_width": SEARCH_BEAM, "per_element_top": SEARCH_PER_EL, "length_normalized": True},
        "stopping_criterion": "Single pass over unique target source cations (stopping after all cations covered); top beam_width beams retained per step.",
        "shared_stage1_context": "All 2x2 configs (A, B, C, D) and PF_Rerank receive identical Stage 1 (method, T, P, atmosphere) and identical frozen Phase 1 Stage 3 evaluator.",
        "process_conditioning_inputs": {
            "A_and_B_MethodAgnostic": "Stage 2 conditioned on agnostic dummy tokens (method=0, T=None, P=None); 1,951-entry vocab + 15 co-reactants; T01 method mask enabled.",
            "C_and_D_ProcessFirst": "Stage 2 conditioned on Stage 1 (method, T_C, pressure_mtorr, atmosphere); 1,951-entry vocab + 15 co-reactants; T01 method mask enabled.",
            "PF_ElementSelector": "Stage 2 unconditioned on (m, T, P); 1,890-entry solid-state vocab without co-reactants; evaluated at matched k=32, beam=32, per_element_top=12.",
        },
    }

    t10 = task_t10_shared_vocab(items_220, items_150, proc_pred, cond_sel, agn_sel, elem_sel)
    t11 = task_t11_evaluate_published_reference_routes(items_220, items_150)

    out = {
        "execution_time_s": round(time.time() - t0, 2),
        "T07_T08_T12_stratified_N220": res_220,
        "T07_T08_T12_temporal_disjoint_N150": res_150,
        "T09_search_fairness_audit": fairness,
        "T10_shared_vocabulary_comparison": t10,
        "T11_published_reference_direct_audit": t11,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("Saved Phase 2 controlled validation to %s (%.1fs)", OUT_JSON, time.time() - t0)


if __name__ == "__main__":
    main()
