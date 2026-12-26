"""Phase 3 — Context and Method-Specific Performance Validation (T13–T18).

Uses strictly the frozen Phase 1 implementation and checkpoints:
  - T13: Paired status-transition matrices:
         (a) Method-Agnostic (A & B) -> ProcessFirst (D)
         (b) No-Physics (C & A) -> ProcessFirst (D)
         (c) L0 (blind) -> L1 (Stage 1 + chamber env) -> L2 (GT condition)
  - T14: Unresolved conditional requirements (exact missing measurements/inputs
         blocking CONDITIONAL -> RECOMMENDED across N=220, N=321, L0/L1/L2, and T17).
  - T15: Fixed-method (equipment specified) vs Flexible-method (equipment selectable)
         planning on N=220, all N=201 held-out thin films, and T_max-constrained probes.
  - T16: Complete method confusion matrix (Stratified N=220, All Test TF+Bulk N=321,
         and Full Test Stage-1 N=7,924) with strict/conditional/exploratory/blocked
         counts and temperature-label availability.
  - T17: Rerun 18-case same-composition comparison (ZnO, TiO2, BaTiO3 x 6 modes) +
         4 end-to-end showcase demos (incl. LiFePO4, SrTiO3 PLD) comparing pre- vs post-Phase 1.
  - T18: Rerun 100-case independent thin-film source-state audit + showcase thin films,
         tracing previously identified failures and post-correction statuses.

Outputs:
  - reports/validation/phase3_context_and_method_validation.json
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.core import Composition

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import (
    ProcessFirstSynthesisPlanner,
    canonicalize_product_form,
)
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.data.nomad_process_schema import NOMADMethodFamily
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.operating_domain import METHOD_DOMAIN_SPEC
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("phase3_validation")

CKPT_PF = CHECKPOINT_DIR / "process_first"
OUT_JSON = REPORTS_DIR / "validation" / "phase3_context_and_method_validation.json"
SEARCH_K = 32
SEARCH_BEAM = 32
SEARCH_PER_EL = 12

STATUS_ORDER = (
    "RECOMMENDED",
    "CONDITIONAL_RECOMMENDATION",
    "EXPLORATORY_PROPOSAL_ONLY",
    "GUARD_BLOCKED",
)

# Independent Pillar-5 source suitability ontology (identical to run_independent_five_pillar_assessment.py)
_IND_LIGANDS: tuple[tuple[str, str], ...] = (
    ("CpMe5", "C10H15"), ("Cp*", "C10H15"), ("CpMe", "C6H7"),
    ("OtBu", "OC4H9"), ("OiPr", "OC3H7"), ("OEt", "OC2H5"), ("OMe", "OCH3"),
    ("NiPr2", "NC6H14"), ("NEt2", "NC4H10"), ("NMe2", "NC2H6"),
    ("acac", "C5H7O2"), ("thd", "C11H19O2"), ("tmhd", "C11H19O2"),
    ("Et", "C2H5"), ("Me", "CH3"), ("iPr", "C3H7"), ("tBu", "C4H9"),
    ("Cp", "C5H5"), ("Ph", "C6H5"),
)
_HYDRATE_OR_DECOMP_RE = re.compile(r"H\d+.*O|CO3|NO3|SO4|\(C2O3\)|C2O4|H9O5|H10SO9|H12\(NO6\)|H14SO11|OH|\(HO\)", re.I)
_MO_VOLATILE_RE = re.compile(r"NMe2|NEt2|NiPr2|OiPr|OtBu|Cp|Me\d|Et\d|acac|tmhd|thd|Cl\d|F\d|Br\d|BH3", re.I)
_CHAMBER_GAS = {"O2", "O3", "O2 plasma", "H2O", "NH3", "N2", "H2", "Ar"}


def _ind_parse_comp(raw: str) -> Composition | None:
    s = re.sub(r"\s*(?:plasma|remote\s*plasma|radical|vapor)\s*", "", str(raw or "").strip(), flags=re.I)
    s = re.sub(r"_(?:base|tip|current|nozzle|iongauge|valve|cell|shutter|source|port)+$", "", s, flags=re.I).strip()
    if not s:
        return None
    exp = s
    for abbr, form in _IND_LIGANDS:
        exp = re.sub(rf"(?:^|(?<=[(\[\dA-Za-z])){re.escape(abbr)}(?=[)\]\dA-Z]|$)", f"({form})", exp)
    exp = exp.replace("[", "(").replace("]", ")")
    exp = re.sub(r"\(\(([^()]+)\)\)", r"(\1)", exp)
    try:
        c = Composition(exp)
        return c if len(c.elements) > 0 else None
    except Exception:
        return None


def _classify_source_suitability(precursors: list[str], method: str, atm: str, p_mtorr: float | None) -> dict[str, Any]:
    issues = []
    classifications = {}
    suitable = True
    for raw in precursors:
        s = str(raw).strip()
        if s in _CHAMBER_GAS or s.lower().endswith("plasma"):
            classifications[s] = "reactive_gas_or_oxidant"
            if method == "pulsed_laser_deposition" and s in ("H2O",):
                suitable = False
                issues.append(f"{s}: condensed water vapor incompatible with PLD target")
            continue
        is_mo_volatile = bool(_MO_VOLATILE_RE.search(s))
        is_hyd_salt = bool(_HYDRATE_OR_DECOMP_RE.search(s))
        comp = _ind_parse_comp(s)
        els = {e.symbol for e in comp.elements} if comp else set()
        if is_mo_volatile:
            classifications[s] = "volatile_metalorganic_or_halide"
            if method in ("pulsed_laser_deposition", "sputter_deposition"):
                suitable = False
                issues.append(f"{s}: volatile/liquid metalorganic or halide inappropriate as solid PLD/sputter ablation target")
        elif is_hyd_salt:
            classifications[s] = "hydrated_or_oxyanion_decomposing_salt"
            if method in ("pulsed_laser_deposition", "sputter_deposition", "molecular_beam_epitaxy", "atomic_layer_deposition"):
                suitable = False
                issues.append(f"{s}: hydrated/oxyanion salt undergoes vacuum outgassing or decomposition; unsuitable as thin-film vapor/ablation source")
        elif els <= {"Ba", "Sr", "Li", "Na", "K", "Rb", "Cs", "Ca"} and len(els) == 1:
            classifications[s] = "reactive_alkali_alkaline_metal"
            if method == "pulsed_laser_deposition" and atm in ("air", "oxygen") and (p_mtorr is None or p_mtorr > 1000.0):
                suitable = False
                issues.append(f"{s}: unpassivated alkali/alkaline-earth metal incompatible with high-pressure O2 PLD target")
        else:
            classifications[s] = "condensed_ceramic_oxide_or_refractory_metal"
            if method == "atomic_layer_deposition":
                suitable = False
                issues.append(f"{s}: non-volatile condensed solid lacks self-limiting ALD vapor pressure")
    return {"source_suitable": suitable, "source_classes": classifications, "suitability_issues": issues}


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


def _status_from_rep(method: str, rep: Any) -> str:
    tier = METHOD_DOMAIN_SPEC.get(method, {}).get("tier", "TIER_3_EXPLORATORY_ONLY")
    if tier == "TIER_3_EXPLORATORY_ONLY":
        return "EXPLORATORY_PROPOSAL_ONLY"
    if rep.accepted:
        return "RECOMMENDED"
    if rep.conditionally_accepted:
        return "CONDITIONAL_RECOMMENDATION"
    return "GUARD_BLOCKED"


def _status_from_plan(res: dict[str, Any]) -> str:
    st = str(res.get("status") or "")
    if st.startswith("GUARD_BLOCKED"):
        return "GUARD_BLOCKED"
    if st in STATUS_ORDER or st == "OUT_OF_DOMAIN_ABSTAINED":
        return st
    best = res.get("best_route") or {}
    return _status_from_rep(str(best.get("method_family") or ""), type("R", (), {"accepted": bool(best.get("accepted")), "conditionally_accepted": bool(best.get("conditionally_accepted"))})())


def _transition_matrix(pairs: list[tuple[str, str]], order: tuple[str, ...] = STATUS_ORDER) -> dict[str, Any]:
    counts = Counter(pairs)
    mat: dict[str, dict[str, int]] = {}
    for r in order:
        mat[r] = {c: int(counts[(r, c)]) for c in order}
    row_totals = {r: sum(mat[r].values()) for r in order}
    col_totals = {c: sum(mat[r][c] for r in order) for c in order}
    rank = {"RECOMMENDED": 3, "CONDITIONAL_RECOMMENDATION": 2, "EXPLORATORY_PROPOSAL_ONLY": 1, "GUARD_BLOCKED": 0}
    upgraded = sum(1 for a, b in pairs if rank[b] > rank[a])
    downgraded = sum(1 for a, b in pairs if rank[b] < rank[a])
    unchanged = sum(1 for a, b in pairs if rank[b] == rank[a])
    return {
        "n": len(pairs),
        "matrix": mat,
        "row_totals_before": row_totals,
        "col_totals_after": col_totals,
        "summary": {
            "upgraded_count": upgraded,
            "downgraded_count": downgraded,
            "unchanged_count": unchanged,
            "blocked_to_recommended": int(counts[("GUARD_BLOCKED", "RECOMMENDED")]),
            "blocked_to_conditional": int(counts[("GUARD_BLOCKED", "CONDITIONAL_RECOMMENDATION")]),
            "conditional_to_recommended": int(counts[("CONDITIONAL_RECOMMENDATION", "RECOMMENDED")]),
            "recommended_to_blocked": int(counts[("RECOMMENDED", "GUARD_BLOCKED")]),
        },
    }


def _describe_conditional_blockers(rep_or_best: Any) -> dict[str, Any]:
    """Identify the exact unresolved physical measurements or experimental inputs keeping a route conditional."""
    if isinstance(rep_or_best, dict):
        pr = rep_or_best.get("physics_report") or rep_or_best
        mf = str(rep_or_best.get("method_family") or pr.get("method_family") or "")
        rejs = list(rep_or_best.get("rejection_reasons") or pr.get("rejection_reasons") or [])
        cons_status = str(rep_or_best.get("conservation_status") or pr.get("conservation_status") or "")
        t_rec = pr.get("temperature_recommendation") or {}
        po = pr.get("process_observables") or {}
    else:
        mf = str(rep_or_best.method_family)
        rejs = list(rep_or_best.rejection_reasons)
        cons_status = str(rep_or_best.conservation_status)
        t_rec = rep_or_best.temperature_recommendation or {}
        po = rep_or_best.process_observables or {}

    pvd_cons = po.get("pvd_conservation") or {}
    missing_inputs: list[str] = []
    reason_tags: list[str] = []

    if cons_status == "source_available_flux_unconstrained" or "OPEN_SYSTEM_FLUX_UNCONSTRAINED_CONDITIONAL" in rejs:
        reason_tags.append("OPEN_SYSTEM_FLUX_UNCONSTRAINED")
        missing_inputs.append("quantitative_source_fluxes_&_incorporation_efficiencies (or verified adsorption_controlled=True)")
    if bool(t_rec.get("abstained")) or "ALD_NEURAL_TEMPERATURE_ABSTAINED_NO_CURATED_WINDOW" in rejs:
        reason_tags.append("ALD_TEMPERATURE_WINDOW_ABSTAINED")
        missing_inputs.append("curated_or_measured_ALD_self_limiting_temperature_window_C")
    if not reason_tags:
        reason_tags.append(f"OTHER_CONDITIONAL({cons_status})")
        missing_inputs.append("unresolved_process_verification")

    return {
        "method_family": mf,
        "conservation_status": cons_status,
        "reason_tags": reason_tags,
        "missing_experimental_inputs": missing_inputs,
        "has_reactive_chamber_gas": bool(pvd_cons.get("has_reactive_gas")),
        "missing_flux_elements": list(pvd_cons.get("unconstrained_elements") or []),
    }


def _select_best_from_cands(tgt: str, cands: list[Any], eff_m: str, t_c: float, dur: float, p_mtorr: float | None, atm: str, stage1_pred: Any, rerank: bool) -> tuple[str, Any, bool]:
    """Evaluate candidate pool and return (status, chosen_rep, is_exact_match)."""
    evals = []
    for c in cands:
        precs = list(c.precursors)
        lp = float(getattr(c, "log_prob", 0.0))
        rep = build_process_physical_representation(
            tgt, precs, eff_m, t_c, dur, pressure_mtorr=p_mtorr, atmosphere_kind=atm,
            stage1_pred=stage1_pred, allow_conservation_recovery=rerank,
        )
        evals.append((rep, lp + rep.physics_score))
    if not evals:
        return "GUARD_BLOCKED", None, False
    if rerank:
        chosen_rep, _ = max(evals, key=lambda x: ((2 if x[0].accepted else (1 if x[0].conditionally_accepted else 0)), x[1]))
    else:
        chosen_rep, _ = evals[0]
    return _status_from_rep(eff_m, chosen_rep), chosen_rep, True


# ==============================================================================
# T13 & T14 (Arch Transitions + L0->L1->L2 + Conditional Blocker Audit)
# ==============================================================================

def run_t13_and_t14(
    items_220: list[dict[str, Any]],
    items_150: list[dict[str, Any]],
    nested_220: list[dict[str, Any]],
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    planner: ProcessFirstSynthesisPlanner,
) -> tuple[dict[str, Any], dict[str, Any]]:
    log.info("Running T13 paired status-transition matrices and T14 conditional blocker audit...")

    def _run_arch_transitions(items: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        st_A, st_B, st_C, st_D = [], [], [], []
        cond_details_D = []
        for it in items:
            tgt = str(it["target_material"])
            form_canon = canonicalize_product_form(str(it.get("product_form") or "unknown"))
            mf_true = str(it.get("method_family") or "bulk_solid_state")
            atm_ctx = it.get("atmosphere_kind") if mf_true != NOMADMethodFamily.BULK_SOLID_STATE.value else None
            p_ctx = it.get("growth_pressure_mtorr")
            routed_m = "bulk_solid_state" if (form_canon == "bulk_powder" and mf_true == "bulk_solid_state") else None
            p1 = proc_pred.predict(tgt, desired_product_form=form_canon, override_method_family=routed_m, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
            eff_m = p1.method_family
            p_eval = p_ctx if p_ctx is not None else p1.growth_pressure_mtorr
            atm_eval = atm_ctx if atm_ctx is not None else p1.atmosphere_kind

            ag_c = agn_sel.predict_sets(tgt, eff_m, None, None, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, atmosphere_kind=atm_eval)
            co_c = cond_sel.predict_sets(tgt, eff_m, p1.primary_temperature_C, p_eval, k=SEARCH_K, beam_width=SEARCH_BEAM, per_element_top=SEARCH_PER_EL, atmosphere_kind=atm_eval)

            sA, _, _ = _select_best_from_cands(tgt, ag_c, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, p1, rerank=False)
            sB, _, _ = _select_best_from_cands(tgt, ag_c, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, p1, rerank=True)
            sC, _, _ = _select_best_from_cands(tgt, co_c, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, p1, rerank=False)
            sD, rD, _ = _select_best_from_cands(tgt, co_c, eff_m, p1.primary_temperature_C, p1.primary_duration_min, p_eval, atm_eval, p1, rerank=True)
            st_A.append(sA); st_B.append(sB); st_C.append(sC); st_D.append(sD)
            if sD == "CONDITIONAL_RECOMMENDATION" and rD is not None:
                cond_details_D.append({"target": tgt, **_describe_conditional_blockers(rD)})

        return {
            "agnostic_reranked_B__to__ProcessFirst_D": _transition_matrix(list(zip(st_B, st_D))),
            "agnostic_raw_A__to__ProcessFirst_D": _transition_matrix(list(zip(st_A, st_D))),
            "no_physics_C__to__ProcessFirst_D": _transition_matrix(list(zip(st_C, st_D))),
        }, cond_details_D

    arch_220, cond_D_220 = _run_arch_transitions(items_220)
    arch_150, cond_D_150 = _run_arch_transitions(items_150)

    # Nested Condition Hierarchy L0 -> L1 -> L2a/L2b on seed=7 n=220 cohort
    st_L0, st_L1, st_L2a, st_L2b = [], [], [], []
    flags = defaultdict(lambda: defaultdict(list))
    cond_L0, cond_L1, cond_L2b = [], [], []
    for it in nested_220:
        tgt, mf_true = str(it["target_material"]), str(it["method_family"])
        form_ctx = str(it.get("product_form") or "unknown")
        gt_precs = it["gt_precs_list"]
        gt_t = it.get("primary_temperature_C")

        res0 = planner.plan(tgt, desired_product_form=form_ctx, top_k_precursors=5)
        s0 = _status_from_plan(res0)
        b0 = res0.get("best_route") or {}
        st_L0.append(s0)
        flags["L0"]["strict"].append(bool(b0.get("accepted")))
        flags["L0"]["admissible"].append(bool(b0.get("accepted") or b0.get("conditionally_accepted")))
        flags["L0"]["top1"].append(any(_canon_set(b0.get("precursors") or []) == g for g in gt_precs) if b0 else False)
        if s0 == "CONDITIONAL_RECOMMENDATION":
            cond_L0.append({"target": tgt, **_describe_conditional_blockers(b0)})

        res1 = planner.plan(
            tgt, desired_product_form=form_ctx,
            atmosphere_kind=it.get("atmosphere_kind") if mf_true != "bulk_solid_state" else None,
            pressure_mtorr=it.get("growth_pressure_mtorr"),
            top_k_precursors=5,
        )
        s1_st = _status_from_plan(res1)
        b1 = res1.get("best_route") or {}
        st_L1.append(s1_st)
        flags["L1"]["strict"].append(bool(b1.get("accepted")))
        flags["L1"]["admissible"].append(bool(b1.get("accepted") or b1.get("conditionally_accepted")))
        flags["L1"]["top1"].append(any(_canon_set(b1.get("precursors") or []) == g for g in gt_precs) if b1 else False)
        if s1_st == "CONDITIONAL_RECOMMENDATION":
            cond_L1.append({"target": tgt, **_describe_conditional_blockers(b1)})

        p1_proxy = proc_pred.predict(tgt, desired_product_form=canonicalize_product_form(form_ctx), override_method_family=mf_true, atmosphere_override=it.get("atmosphere_kind"), pressure_override_mtorr=it.get("growth_pressure_mtorr"))
        t_use = float(gt_t) if gt_t is not None else p1_proxy.primary_temperature_C
        dur_use = float(it.get("primary_duration_min") or p1_proxy.primary_duration_min)
        atm_use = it.get("atmosphere_kind") or p1_proxy.atmosphere_kind
        cands_gt = cond_sel.predict_sets(tgt, method_family=mf_true, T_C=t_use, pressure_mtorr=it.get("growth_pressure_mtorr"), atmosphere_kind=it.get("atmosphere_kind"), k=5, length_normalize=True)

        for lv_name, s1_arg, st_list, c_list in (
            ("L2a", None, st_L2a, None),
            ("L2b", p1_proxy, st_L2b, cond_L2b),
        ):
            s2, r2, _ = _select_best_from_cands(tgt, cands_gt, mf_true, t_use, dur_use, it.get("growth_pressure_mtorr"), atm_use, s1_arg, rerank=True)
            st_list.append(s2)
            flags[lv_name]["strict"].append(bool(r2 and r2.accepted))
            flags[lv_name]["admissible"].append(bool(r2 and (r2.accepted or r2.conditionally_accepted)))
            flags[lv_name]["top1"].append(any(_canon_set(r2.effective_precursors) == g for g in gt_precs) if r2 else False)
            if s2 == "CONDITIONAL_RECOMMENDATION" and r2 is not None and c_list is not None:
                c_list.append({"target": tgt, **_describe_conditional_blockers(r2)})

    def _summarize_cond_blockers(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_reason = Counter()
        by_method = Counter()
        by_missing_input = Counter()
        by_method_and_reason = Counter()
        reactive_gas_yes_no = Counter()
        for r in rows:
            by_method[r["method_family"]] += 1
            reactive_gas_yes_no[f"{r['method_family']}__reactive_gas={r['has_reactive_chamber_gas']}"] += 1
            for t in r["reason_tags"]:
                by_reason[t] += 1
                by_method_and_reason[f"{r['method_family']}::{t}"] += 1
            for mi in r["missing_experimental_inputs"]:
                by_missing_input[mi] += 1
        return {
            "n_conditional_routes": len(rows),
            "by_reason_tag": dict(by_reason),
            "by_method_family": dict(by_method),
            "by_method_and_reason": dict(by_method_and_reason),
            "by_missing_experimental_input": dict(by_missing_input),
            "reactive_chamber_gas_split": dict(reactive_gas_yes_no),
            "sample_records": rows[:8],
        }

    t13 = {
        "Stratified_N220_architecture_transitions": arch_220,
        "Temporal_N150_architecture_transitions": arch_150,
        "Nested_Condition_N220_summary_rates": {
            lv: {k: round(float(np.mean(v)), 4) for k, v in m.items()} for lv, m in flags.items()
        },
        "L0_to_L1_transition": _transition_matrix(list(zip(st_L0, st_L1))),
        "L1_to_L2a_transition": _transition_matrix(list(zip(st_L1, st_L2a))),
        "L1_to_L2b_transition": _transition_matrix(list(zip(st_L1, st_L2b))),
    }
    t14 = {
        "Stratified_N220_D_ProcessFirst_conditionals": _summarize_cond_blockers(cond_D_220),
        "Temporal_N150_D_ProcessFirst_conditionals": _summarize_cond_blockers(cond_D_150),
        "Nested_L0_conditionals": _summarize_cond_blockers(cond_L0),
        "Nested_L1_conditionals": _summarize_cond_blockers(cond_L1),
        "Nested_L2b_conditionals": _summarize_cond_blockers(cond_L2b),
    }
    return t13, t14


# ==============================================================================
# T15 (Fixed-Method vs Flexible-Method Planning) & T16 (Complete Method Confusion Matrix)
# ==============================================================================

def run_t15_and_t16(
    items_220: list[dict[str, Any]],
    all_test_tf: list[dict[str, Any]],
    all_test_recs: list[dict[str, Any]],
    proc_pred: ProcessProtocolPredictor,
    planner: ProcessFirstSynthesisPlanner,
) -> tuple[dict[str, Any], dict[str, Any]]:
    log.info("Running T15 (Fixed vs Flexible planning) and T16 (Complete method confusion matrix)...")

    def _eval_cohort(label: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        slices = ("overall", "bulk_solid_state", "thin_film")
        agg = {
            sl: {mode: defaultdict(list) for mode in ("flexible", "fixed_gt_method")}
            for sl in slices
        }
        trans_pairs = []
        conf_counts: dict[str, Counter] = defaultdict(Counter)
        cell_stats: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        ref_method_totals = Counter()
        ref_has_T = Counter()

        for it in items:
            tgt = str(it["target_material"])
            form_ctx = str(it.get("product_form") or "unknown")
            mf_true = str(it.get("method_family") or "bulk_solid_state")
            atm_ctx = it.get("atmosphere_kind") if mf_true != NOMADMethodFamily.BULK_SOLID_STATE.value else None
            p_ctx = it.get("growth_pressure_mtorr")
            gt_precs = it.get("gt_precs_list") or ([_canon_set(it["precursor_names"])] if it.get("precursor_names") else [])
            has_T = it.get("primary_temperature_C") is not None and pd.notna(it.get("primary_temperature_C"))

            ref_method_totals[mf_true] += 1
            if has_T:
                ref_has_T[mf_true] += 1

            sl_list = ("overall", "bulk_solid_state" if mf_true == "bulk_solid_state" else "thin_film")

            # Flexible (form-only / env given, equipment NOT fixed)
            res_flex = planner.plan(
                tgt, desired_product_form=form_ctx, override_method_family=None,
                atmosphere_kind=atm_ctx, pressure_mtorr=p_ctx, top_k_precursors=SEARCH_K,
            )
            st_flex = _status_from_plan(res_flex)
            b_flex = res_flex.get("best_route") or {}
            pred_mf = str(b_flex.get("method_family") or (res_flex.get("stage1_process_prediction") or {}).get("method_family") or "unknown")

            conf_counts[mf_true][pred_mf] += 1
            cell_stats[mf_true][pred_mf][st_flex] += 1
            if has_T:
                cell_stats[mf_true][pred_mf]["has_GT_T_C"] += 1

            suit_flex = _classify_source_suitability(b_flex.get("precursors") or [], pred_mf, str(b_flex.get("atmosphere_kind") or "vacuum"), b_flex.get("pressure_mtorr"))["source_suitable"] if b_flex else False
            for sl in sl_list:
                agg[sl]["flexible"]["strict"].append(bool(b_flex.get("accepted")))
                agg[sl]["flexible"]["admissible"].append(bool(b_flex.get("accepted") or b_flex.get("conditionally_accepted")))
                agg[sl]["flexible"]["method_match"].append(pred_mf == mf_true)
                agg[sl]["flexible"]["top1_exact"].append(any(_canon_set(b_flex.get("precursors") or []) == g for g in gt_precs) if (b_flex and gt_precs) else False)
                agg[sl]["flexible"]["source_suitable"].append(suit_flex)

            # Fixed (user specifies equipment override_method_family = mf_true)
            res_fix = planner.plan(
                tgt, desired_product_form=form_ctx, override_method_family=mf_true,
                atmosphere_kind=atm_ctx, pressure_mtorr=p_ctx, top_k_precursors=SEARCH_K,
            )
            st_fix = _status_from_plan(res_fix)
            b_fix = res_fix.get("best_route") or {}
            fix_mf = str(b_fix.get("method_family") or mf_true)
            suit_fix = _classify_source_suitability(b_fix.get("precursors") or [], fix_mf, str(b_fix.get("atmosphere_kind") or "vacuum"), b_fix.get("pressure_mtorr"))["source_suitable"] if b_fix else False
            for sl in sl_list:
                agg[sl]["fixed_gt_method"]["strict"].append(bool(b_fix.get("accepted")))
                agg[sl]["fixed_gt_method"]["admissible"].append(bool(b_fix.get("accepted") or b_fix.get("conditionally_accepted")))
                agg[sl]["fixed_gt_method"]["method_match"].append(fix_mf == mf_true)
                agg[sl]["fixed_gt_method"]["top1_exact"].append(any(_canon_set(b_fix.get("precursors") or []) == g for g in gt_precs) if (b_fix and gt_precs) else False)
                agg[sl]["fixed_gt_method"]["source_suitable"].append(suit_fix)

            trans_pairs.append((st_flex, st_fix))

        summary = {}
        for sl, modes in agg.items():
            summary[sl] = {
                m: {
                    "n": len(vals["strict"]),
                    **{k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in vals.items()},
                }
                for m, vals in modes.items()
            }

        all_methods = sorted(set(ref_method_totals.keys()) | {pm for c in conf_counts.values() for pm in c.keys()})
        confusion = {
            rm: {
                "n_ref": int(ref_method_totals[rm]),
                "has_GT_T_C": int(ref_has_T[rm]),
                "temp_label_availability": round(ref_has_T[rm] / max(ref_method_totals[rm], 1), 4),
                "predicted_counts": {pm: int(conf_counts[rm][pm]) for pm in all_methods if conf_counts[rm][pm] > 0},
                "status_breakdown": {
                    st: int(sum(cell_stats[rm][pm][st] for pm in all_methods)) for st in STATUS_ORDER
                },
                "by_pred_cell": {
                    pm: dict(cell_stats[rm][pm]) for pm in all_methods if conf_counts[rm][pm] > 0
                },
            }
            for rm in sorted(ref_method_totals.keys())
        }
        return {
            "fixed_vs_flexible_summary": summary,
            "flexible_to_fixed_transition": _transition_matrix(trans_pairs),
            "method_confusion_and_outcomes": confusion,
        }

    # Cohort 1: Stratified N=220
    ev_n220 = _eval_cohort("Stratified_N220", items_220)
    # Cohort 2: All 201 held-out thin-film records (includes all 13 ALD, 31 PLD, 13 PVD-other, 144 Sputter) + 120 bulk = 321
    bulk_120 = [x for x in items_220 if x["method_family"] == "bulk_solid_state"]
    ev_n321 = _eval_cohort("All_HeldOut_ThinFilm_201_Plus_Bulk_120", bulk_120 + all_test_tf)

    # Full held-out test set Stage-1 confusion matrix (N=7,924) + T label availability
    full_conf: dict[str, Counter] = defaultdict(Counter)
    full_ref = Counter()
    full_has_T = Counter()
    for r in all_test_recs:
        rm = str(r["method_family"])
        form_canon = canonicalize_product_form(str(r.get("product_form") or "unknown"))
        atm_ctx = r.get("atmosphere_kind") if rm != NOMADMethodFamily.BULK_SOLID_STATE.value else None
        p_ctx = r.get("growth_pressure_mtorr")
        p1 = proc_pred.predict(str(r["target_material"]), desired_product_form=form_canon, atmosphere_override=atm_ctx, pressure_override_mtorr=p_ctx)
        full_conf[rm][p1.method_family] += 1
        full_ref[rm] += 1
        if r.get("primary_temperature_C") is not None and pd.notna(r.get("primary_temperature_C")):
            full_has_T[rm] += 1

    full_stage1_cm = {
        rm: {
            "n_ref": int(full_ref[rm]),
            "has_GT_T_C": int(full_has_T[rm]),
            "temp_label_availability": round(full_has_T[rm] / max(full_ref[rm], 1), 4),
            "predicted_counts": dict(full_conf[rm]),
            "recall": round(full_conf[rm][rm] / max(full_ref[rm], 1), 4),
        }
        for rm in sorted(full_ref.keys())
    }

    # Constraint-Induced Equipment Switching Probes (T_max=250°C polymer thermal budget)
    switch_probes = []
    for tgt in ("ZnO", "Al2O3", "TiO2"):
        r_flex = planner.plan(tgt, desired_product_form="thin_film", max_temp_C=250.0, top_k_precursors=SEARCH_K)
        r_fix_pld = planner.plan(tgt, desired_product_form="thin_film", override_method_family="pulsed_laser_deposition", max_temp_C=250.0, top_k_precursors=SEARCH_K)
        r_fix_ald = planner.plan(tgt, desired_product_form="thin_film", override_method_family="atomic_layer_deposition", max_temp_C=250.0, top_k_precursors=SEARCH_K)
        switch_probes.append({
            "target": tgt,
            "constraint": "desired_product_form=thin_film, max_temperature_C=250.0",
            "flexible": {
                "method": (r_flex.get("best_route") or {}).get("method_family"),
                "status": r_flex.get("status"),
                "T_C": (r_flex.get("best_route") or {}).get("T_C"),
                "precursors": (r_flex.get("best_route") or {}).get("precursors"),
            },
            "fixed_pld": {
                "method": (r_fix_pld.get("best_route") or {}).get("method_family"),
                "status": r_fix_pld.get("status"),
                "T_C": (r_fix_pld.get("best_route") or {}).get("T_C"),
                "precursors": (r_fix_pld.get("best_route") or {}).get("precursors"),
                "rejections": (r_fix_pld.get("best_route") or {}).get("rejection_reasons"),
            },
            "fixed_ald": {
                "method": (r_fix_ald.get("best_route") or {}).get("method_family"),
                "status": r_fix_ald.get("status"),
                "T_C": (r_fix_ald.get("best_route") or {}).get("T_C"),
                "precursors": (r_fix_ald.get("best_route") or {}).get("precursors"),
            },
        })

    t15 = {
        "Stratified_N220": {
            "summary": ev_n220["fixed_vs_flexible_summary"],
            "flexible_to_fixed_transition": ev_n220["flexible_to_fixed_transition"],
        },
        "All_HeldOut_ThinFilm_201_Plus_Bulk_120": {
            "summary": ev_n321["fixed_vs_flexible_summary"],
            "flexible_to_fixed_transition": ev_n321["flexible_to_fixed_transition"],
        },
        "thermal_budget_250C_equipment_switching_probes": switch_probes,
    }
    t16 = {
        "Stratified_N220_full_pipeline_confusion": ev_n220["method_confusion_and_outcomes"],
        "All_HeldOut_ThinFilm_201_Plus_Bulk_120_full_pipeline_confusion": ev_n321["method_confusion_and_outcomes"],
        "Full_HeldOut_Test_N7924_stage1_confusion": {
            "n_total": int(sum(full_ref.values())),
            "overall_method_accuracy": round(sum(full_conf[m][m] for m in full_ref) / max(sum(full_ref.values()), 1), 4),
            "by_reference_method": full_stage1_cm,
        },
    }
    return t15, t16


# ==============================================================================
# T17 (18-Case Same-Composition Comparison & Demos) + T18 (100-Case Thin-Film Audit)
# ==============================================================================

def run_t17_and_t18(
    all_test_tf_with_precs: list[dict[str, Any]],
    planner: ProcessFirstSynthesisPlanner,
) -> tuple[dict[str, Any], dict[str, Any]]:
    log.info("Running T17 (18-case same-composition comparison) and T18 (100-case thin-film audit)...")
    prev_showcase = json.load(open(REPORTS_DIR / "validation" / "publication_showcase_bundle.json", encoding="utf-8"))
    prev_p5 = json.load(open(REPORTS_DIR / "validation" / "independent_five_pillar_assessment.json", encoding="utf-8"))["pillar_5_thin_film_source_suitability"]

    # T17 Part A: 4 End-to-End Demos (incl. LiFePO4 & SrTiO3 PLD)
    demo_specs = [
        ("DEMO_1_BaTiO3_Bulk_Powder", {"target": "BaTiO3", "desired_product_form": "bulk_powder"}),
        ("DEMO_2_LiFePO4_Inert_Olivine", {"target": "LiFePO4", "desired_product_form": "bulk_powder", "atmosphere_kind": "inert"}),
        ("DEMO_3_SrTiO3_PLD_Epitaxial_Film", {"target": "SrTiO3", "desired_product_form": "epitaxial_thin_film", "override_method_family": "pulsed_laser_deposition", "substrate_material": "Al2O3", "pressure_mtorr": 50.0}),
        ("DEMO_4_TiO2_Hydrothermal_OOD_Abstention", {"target": "TiO2", "desired_product_form": "hydrothermal"}),
    ]
    prev_demos_map = {d["demo_id"]: d["result"] for d in prev_showcase["end_to_end_demonstrations"]}
    demos_out = []
    for did, kw in demo_specs:
        res = planner.plan(**kw, top_k_precursors=SEARCH_K)
        best = res.get("best_route") or {}
        s1 = res.get("stage1_process_prediction") or {}
        prev_r = prev_demos_map.get(did, {})
        mf_b = str(best.get("method_family") or "")
        ind_ev = _classify_source_suitability(best.get("precursors") or [], mf_b, str(best.get("atmosphere_kind") or "vacuum"), best.get("pressure_mtorr")) if (best and mf_b != "bulk_solid_state") else {"source_suitable": True, "suitability_issues": []}
        demos_out.append({
            "demo_id": did,
            "before_phase1": {
                "status": prev_r.get("status"),
                "stage1_T_C": prev_r.get("stage1_T_C"),
                "best_method": prev_r.get("best_method"),
                "best_precursors": prev_r.get("best_precursors"),
                "rejection_reasons": prev_r.get("rejection_reasons"),
            },
            "after_phase1": {
                "status": res.get("status"),
                "stage1_method": s1.get("method_family"),
                "stage1_T_C": round(float(s1["primary_temperature_C"]), 1) if s1.get("primary_temperature_C") is not None else None,
                "stage1_P_mtorr": s1.get("growth_pressure_mtorr"),
                "stage1_atm": s1.get("atmosphere_kind"),
                "best_method": best.get("method_family"),
                "best_precursors": best.get("precursors"),
                "best_T_C": best.get("T_C"),
                "best_atmosphere": best.get("atmosphere_kind"),
                "best_pressure_mtorr": best.get("pressure_mtorr"),
                "conservation_status": best.get("conservation_status"),
                "rejection_reasons": best.get("rejection_reasons"),
                "independent_source_suitable": ind_ev["source_suitable"],
                "independent_suitability_issues": ind_ev["suitability_issues"],
                "conditional_blockers": _describe_conditional_blockers(best) if res.get("status") == "CONDITIONAL_RECOMMENDATION" else None,
            },
        })

    # T17 Part B: 18-case same-composition comparison (3 targets x 6 modes)
    modes = [
        ("bulk_solid_state", {"desired_product_form": "bulk_powder", "override_method_family": "bulk_solid_state"}),
        ("pulsed_laser_deposition", {"desired_product_form": "thin_film", "override_method_family": "pulsed_laser_deposition", "substrate_material": "Al2O3"}),
        ("sputter_deposition", {"desired_product_form": "thin_film", "override_method_family": "sputter_deposition", "substrate_material": "SiO2"}),
        ("molecular_beam_epitaxy", {"desired_product_form": "thin_film", "override_method_family": "molecular_beam_epitaxy", "substrate_material": "SrTiO3"}),
        ("atomic_layer_deposition", {"desired_product_form": "thin_film", "override_method_family": "atomic_layer_deposition", "substrate_material": "Si"}),
        ("hydrothermal_OOD", {"desired_product_form": "hydrothermal"}),
    ]
    prev_18 = prev_showcase["same_composition_different_method_comparison"]
    comp_18_rows = []
    n_stage1_method_propagated = 0
    n_non_ood_suitable_before, n_non_ood_suitable_after = 0, 0
    n_non_ood_tf = 0

    for tgt in ("ZnO", "TiO2", "BaTiO3"):
        prev_map = {r["mode_label"]: r for r in prev_18[tgt]}
        for lbl, kw in modes:
            res = planner.plan(target=tgt, **kw, top_k_precursors=SEARCH_K)
            best = res.get("best_route") or {}
            s1 = res.get("stage1_process_prediction") or {}
            pr = prev_map[lbl]
            mf_b = str(best.get("method_family") or "")

            ov = kw.get("override_method_family")
            if ov and s1.get("method_family") == ov:
                n_stage1_method_propagated += 1

            ind_after = None
            ind_before = None
            if not res.get("abstained") and mf_b != "bulk_solid_state":
                n_non_ood_tf += 1
                ind_after = _classify_source_suitability(best.get("precursors") or [], mf_b, str(best.get("atmosphere_kind") or "vacuum"), best.get("pressure_mtorr"))
                ind_before = _classify_source_suitability(pr.get("best_precursors") or [], str(pr.get("best_method") or mf_b), str(pr.get("best_atmosphere") or "vacuum"), pr.get("best_pressure_mtorr"))
                if ind_before["source_suitable"]:
                    n_non_ood_suitable_before += 1
                if ind_after["source_suitable"]:
                    n_non_ood_suitable_after += 1

            comp_18_rows.append({
                "target": tgt,
                "mode_label": lbl,
                "before_phase1": {
                    "status": pr.get("status"),
                    "stage1_method": pr.get("stage1_method"),
                    "stage1_T_C": pr.get("stage1_T_C"),
                    "stage1_atm": pr.get("stage1_atm"),
                    "best_precursors": pr.get("best_precursors"),
                    "rejection_reasons": pr.get("rejection_reasons"),
                    "independent_source_suitable": ind_before["source_suitable"] if ind_before else True,
                },
                "after_phase1": {
                    "status": res.get("status"),
                    "stage1_method": s1.get("method_family"),
                    "stage1_T_C": round(float(s1["primary_temperature_C"]), 1) if s1.get("primary_temperature_C") is not None else None,
                    "stage1_P_mtorr": s1.get("growth_pressure_mtorr"),
                    "stage1_atm": s1.get("atmosphere_kind"),
                    "best_method": best.get("method_family"),
                    "best_precursors": best.get("precursors"),
                    "best_T_C": best.get("T_C"),
                    "best_atmosphere": best.get("atmosphere_kind"),
                    "best_pressure_mtorr": best.get("pressure_mtorr"),
                    "rejection_reasons": best.get("rejection_reasons"),
                    "independent_source_suitable": ind_after["source_suitable"] if ind_after else True,
                    "independent_suitability_issues": ind_after["suitability_issues"] if ind_after else [],
                    "conditional_blockers": _describe_conditional_blockers(best) if res.get("status") == "CONDITIONAL_RECOMMENDATION" else None,
                },
            })

    t17 = {
        "n_combinations": len(comp_18_rows),
        "stage1_override_propagation_count": f"{n_stage1_method_propagated}/15",
        "thin_film_source_suitability_12_routes": {
            "before_phase1": f"{n_non_ood_suitable_before}/{n_non_ood_tf}",
            "after_phase1": f"{n_non_ood_suitable_after}/{n_non_ood_tf}",
        },
        "18_case_comparison_matrix": comp_18_rows,
        "showcase_4_demos_before_vs_after": demos_out,
    }

    # T18: 100-Case Independent Thin-Film Source-State Audit (exact same tf_pool[:100])
    tf_100 = all_test_tf_with_precs[:100]
    prev_failures = {f["target"]: f for f in prev_p5["unseen_thin_film_test_cohort_n100"]["sample_unsuitable_cases"]}

    def _audit_tf100(top_k: int) -> dict[str, Any]:
        by_method = defaultdict(lambda: {"n": 0, "suitable": 0, "strict": 0, "conditional": 0, "blocked": 0, "issues": Counter()})
        n_ok = 0
        failures = []
        tracked_prev_failures = []
        for rec in tf_100:
            tgt = str(rec["target_material"])
            res = planner.plan(tgt, desired_product_form=rec.get("product_form") or "thin_film", top_k_precursors=top_k)
            best = res.get("best_route") or {}
            mf = str(best.get("method_family") or "unknown")
            ev_tf = _classify_source_suitability(best.get("precursors") or [], mf, str(best.get("atmosphere_kind") or "vacuum"), best.get("pressure_mtorr"))
            by_method[mf]["n"] += 1
            if best.get("accepted"):
                by_method[mf]["strict"] += 1
            elif best.get("conditionally_accepted"):
                by_method[mf]["conditional"] += 1
            else:
                by_method[mf]["blocked"] += 1
            if ev_tf["source_suitable"]:
                by_method[mf]["suitable"] += 1
                n_ok += 1
            else:
                for iss in ev_tf["suitability_issues"]:
                    by_method[mf]["issues"][iss.split(":")[1].strip()] += 1
                failures.append({"target": tgt, "method": mf, "precursors": best.get("precursors"), "planner_status": res.get("status"), "issues": ev_tf["suitability_issues"]})

            if tgt in prev_failures:
                pf = prev_failures[tgt]
                tracked_prev_failures.append({
                    "target": tgt,
                    "before_phase1": {"method": pf["method"], "precursors": pf["precursors"], "issues": pf["issues"]},
                    "after_phase1": {
                        "method": mf,
                        "precursors": best.get("precursors"),
                        "planner_status": res.get("status"),
                        "rejection_reasons": best.get("rejection_reasons"),
                        "independent_source_suitable": ev_tf["source_suitable"],
                        "issues": ev_tf["suitability_issues"],
                    },
                })
        return {
            "top_k_precursors": top_k,
            "n_evaluated": len(tf_100),
            "suitable_count": n_ok,
            "suitable_rate": round(n_ok / max(len(tf_100), 1), 4),
            "by_predicted_method": {
                k: {**{kk: vv for kk, vv in v.items() if kk != "issues"}, "rate": round(v["suitable"] / max(v["n"], 1), 4), "issue_types": dict(v["issues"])}
                for k, v in by_method.items()
            },
            "previously_identified_failures_post_correction": tracked_prev_failures,
            "post_correction_failures": failures,
        }

    t18 = {
        "baseline_pre_phase1": {
            "unseen_100_suitable_count": prev_p5["unseen_thin_film_test_cohort_n100"]["suitable_count"],
            "unseen_100_suitable_rate": prev_p5["unseen_thin_film_test_cohort_n100"]["suitable_rate"],
            "unseen_100_previous_failures": prev_p5["unseen_thin_film_test_cohort_n100"]["sample_unsuitable_cases"],
            "showcase_thin_film_suitable_count": prev_p5["showcase_thin_film_audit"]["suitable_count"],
            "showcase_thin_film_suitable_rate": prev_p5["showcase_thin_film_audit"]["suitable_rate"],
        },
        "post_phase1_k5_matched_to_baseline": _audit_tf100(5),
        "post_phase1_k32_full_budget": _audit_tf100(32),
        "showcase_previous_failure_DEMO3_SrTiO3_PLD": next(d for d in demos_out if d["demo_id"] == "DEMO_3_SrTiO3_PLD_Epitaxial_Film"),
    }
    return t17, t18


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

    all_test_recs = [records[int(i)] for i in test_idx]
    bulk_pool = [r for r in all_test_recs if r["method_family"] == "bulk_solid_state" and r["precursor_names"]]
    tf_pool_all = [r for r in all_test_recs if r["method_family"] != "bulk_solid_state"]
    tf_pool_precs = [r for r in tf_pool_all if r["precursor_names"]]

    gt_lookup = defaultdict(list)
    for r in bulk_pool + tf_pool_precs:
        cs = _canon_set(r["precursor_names"])
        if cs:
            gt_lookup[(r["method_family"], r["reduced_target"])].append(cs)

    def _enrich(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                **r,
                "raw_gt_precs": list(r["precursor_names"]),
                "gt_precs_list": gt_lookup[(r["method_family"], r["reduced_target"])] or ([_canon_set(r["precursor_names"])] if r["precursor_names"] else []),
            }
            for r in recs
        ]

    # Cohort 1: Stratified N=220 (exact Phase 2 seed=77 benchmark)
    rng77 = np.random.default_rng(77)
    items_220 = _enrich([bulk_pool[int(i)] for i in rng77.choice(len(bulk_pool), size=120, replace=False)] + tf_pool_precs[:100])

    # Cohort 2: Temporal Disjoint N=150 (exact Phase 2 2021-2024 chemically disjoint bulk benchmark)
    trv_idx = np.concatenate([train_idx, val_idx])
    trv_dois = {str(records[int(i)]["group_key"]).strip().lower() for i in trv_idx if "/" in str(records[int(i)]["group_key"])}
    trv_red = {records[int(i)]["reduced_target"] for i in trv_idx}
    trv_cs = {_chemsys(records[int(i)]["target_material"]) for i in trv_idx}
    rdf = pd.read_parquet(PROCESSED_DIR / "records.parquet", columns=["doi", "target", "precursors", "max_heating_T_C", "atmosphere_at_max_T", "year"])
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
            "target_material": tgt, "reduced_target": pt.reduced, "product_form": "bulk_powder",
            "method_family": "bulk_solid_state",
            "primary_temperature_C": float(row["max_heating_T_C"]) if pd.notna(row.get("max_heating_T_C")) else None,
            "atmosphere_kind": str(row.get("atmosphere_at_max_T") or "air"),
            "raw_gt_precs": pr, "gt_precs_list": [_canon_set(pr)],
        })
        if len(items_150) >= 150:
            break

    # Cohort 3: Nested L0/L1/L2 n=220 (exact seed=7 cohort from resolve_inconsistencies_and_leakage_audit.py)
    bulk_valid_t = [r for r in bulk_pool if r.get("primary_temperature_C") is not None]
    rng7 = np.random.default_rng(7)
    nested_220 = _enrich([bulk_valid_t[int(i)] for i in rng7.choice(len(bulk_valid_t), size=110, replace=False)] + tf_pool_precs[:110])

    t13, t14 = run_t13_and_t14(items_220, items_150, nested_220, proc_pred, cond_sel, agn_sel, planner)
    t15, t16 = run_t15_and_t16(items_220, _enrich(tf_pool_all), all_test_recs, proc_pred, planner)
    t17, t18 = run_t17_and_t18(tf_pool_precs, planner)

    out = {
        "execution_time_s": round(time.time() - t0, 2),
        "T13_paired_status_transition_matrices": t13,
        "T14_unresolved_conditional_requirements": t14,
        "T15_fixed_vs_flexible_method_planning": t15,
        "T16_complete_method_confusion_matrix": t16,
        "T17_18case_same_composition_comparison": t17,
        "T18_100case_thin_film_source_state_audit": t18,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("Saved Phase 3 validation to %s (%.1fs)", OUT_JSON, time.time() - t0)


if __name__ == "__main__":
    main()
