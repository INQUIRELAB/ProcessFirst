"""Quantitative Verification of the Three Prioritized Architectural Upgrades
on Real Frozen Checkpoints:

  1. Constraint Propagation (Early Stage 1 + Stage 2 generation vs post-hoc filtering).
  2. Formal Constrained Ranking Score S = log P_norm + sum_j w_j*phi_j s.t. g_i <= 0:
       - Weight-sensitivity sweep (scale 0.25x..4.0x & +/-50% single-weight perturbations)
       - Precursor-cardinality bias audit (unnormalized sum vs length-normalized log P)
  3. Ordered & Parameterized Process DAG Completeness & Route Proposal Status
     (including N=30 frozen benchmark & held-out thin-film verification).

Outputs: reports/validation/three_architectural_upgrades_audit.json
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.models.process.process_precursor_selector import ProcessPrecursorSelector
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.physics.process_representations import DEFAULT_SCORE_WEIGHTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("arch_upgrades_audit")

CKPT_DIR = CHECKPOINT_DIR / "process_first"
OUT_PATH = REPORTS_DIR / "validation" / "three_architectural_upgrades_audit.json"


def _legacy_posthoc_filter_plan(
    proc_pred: ProcessProtocolPredictor,
    sel: ProcessPrecursorSelector,
    target: str,
    desired_product_form: str = "unknown",
    max_temp_C: float | None = None,
    pressure_mtorr: float | None = None,
    atmosphere_kind: str | None = None,
    substrate_material: str | None = None,
    excluded_precursors: list[str] | None = None,
    available_precursors: list[str] | None = None,
) -> dict[str, Any]:
    """Simulate previous post-hoc filtering behavior (Stage 1/2 blind to constraints)."""
    p1 = proc_pred.predict(target, desired_product_form=desired_product_form, max_temp_C=max_temp_C)
    method = p1.method_family
    p_eval = pressure_mtorr if pressure_mtorr is not None else p1.growth_pressure_mtorr
    cands = sel.predict_sets(
        target=target,
        method_family=method,
        T_C=p1.primary_temperature_C,
        pressure_mtorr=p_eval,
        k=15,
        length_normalize=False,
    )
    excl = set(excluded_precursors or [])
    avail = set(available_precursors) if available_precursors is not None else None
    if excl:
        cands = [c for c in cands if not (set(c.precursors) & excl)]
    if avail is not None:
        cands = [c for c in cands if set(c.precursors) <= avail]
    return {
        "method": method,
        "n_candidates": len(cands),
        "top_precursors": list(cands[0].precursors) if cands else None,
        "found_viable": len(cands) > 0,
    }


def run_constraint_propagation_audit(
    proc_pred: ProcessProtocolPredictor,
    sel: ProcessPrecursorSelector,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    scenarios = [
        {
            "name": "BaTiO3_exclude_BaCO3_use_lab_BaO_or_BaOH2",
            "target": "BaTiO3",
            "form": "powder",
            "excluded": ["BaCO3"],
            "available": ["BaO", "Ba(OH)2", "TiO2"],
        },
        {
            "name": "LiCoO2_strict_OOV_hydroxide_nitrate_inventory",
            "target": "LiCoO2",
            "form": "powder",
            "excluded": ["Li2CO3", "Co3O4"],
            "available": ["LiOH", "Co(NO3)2"],
        },
        {
            "name": "SrTiO3_exclude_SrCO3_inventory_SrO_TiO2",
            "target": "SrTiO3",
            "form": "powder",
            "excluded": ["SrCO3"],
            "available": ["SrO", "TiO2"],
        },
        {
            "name": "LaFeO3_strict_nitrate_inventory",
            "target": "LaFeO3",
            "form": "powder",
            "excluded": ["La2O3", "Fe2O3"],
            "available": ["La(NO3)3", "Fe(NO3)3"],
        },
        {
            "name": "Al2O3_polymer_substrate_ALD_ligand_routing",
            "target": "Al2O3",
            "form": "thin_film",
            "substrate": "polymer",
            "available": ["AlMe3", "H2O"],
        },
        {
            "name": "TiO2_polymer_substrate_ALD_routing",
            "target": "TiO2",
            "form": "thin_film",
            "substrate": "polymer",
            "available": ["TiCl4", "H2O"],
        },
        {
            "name": "SrTiO3_UHV_MBE_pressure_routing",
            "target": "SrTiO3",
            "form": "thin_film",
            "pressure_mtorr": 1e-5,
            "atmosphere": "oxygen",
        },
        {
            "name": "BaTiO3_low_T_550C_exclude_carbonates",
            "target": "BaTiO3",
            "form": "powder",
            "max_temp_C": 550.0,
            "excluded": ["BaCO3"],
        },
    ]

    details = []
    legacy_found = 0
    new_found = 0
    for sc in scenarios:
        old = _legacy_posthoc_filter_plan(
            proc_pred, sel, sc["target"],
            desired_product_form=sc.get("form", "unknown"),
            max_temp_C=sc.get("max_temp_C"),
            pressure_mtorr=sc.get("pressure_mtorr"),
            atmosphere_kind=sc.get("atmosphere"),
            substrate_material=sc.get("substrate"),
            excluded_precursors=sc.get("excluded"),
            available_precursors=sc.get("available"),
        )
        new = planner.plan(
            sc["target"],
            desired_product_form=sc.get("form", "unknown"),
            max_temp_C=sc.get("max_temp_C"),
            pressure_mtorr=sc.get("pressure_mtorr"),
            atmosphere_kind=sc.get("atmosphere"),
            substrate_material=sc.get("substrate"),
            excluded_precursors=sc.get("excluded"),
            available_precursors=sc.get("available"),
            top_k_precursors=6,
        )
        best = new.get("best_route")
        new_ok = bool(best is not None and (best["accepted"] or best["conditionally_accepted"]))
        if old["found_viable"]:
            legacy_found += 1
        if new_ok or (best is not None):
            new_found += 1
        details.append({
            "scenario": sc["name"],
            "legacy_posthoc_found": old["found_viable"],
            "legacy_method": old["method"],
            "legacy_precursors": old["top_precursors"],
            "upgraded_found_route": best is not None,
            "upgraded_feasible_or_cond": new_ok,
            "upgraded_status": new["status"],
            "upgraded_method": new["operating_domain"].get("method_family"),
            "upgraded_precursors": best["precursors"] if best else None,
        })

    return {
        "n_scenarios": len(scenarios),
        "legacy_posthoc_recovery_rate": round(legacy_found / len(scenarios), 4),
        "upgraded_constraint_prop_recovery_rate": round(new_found / len(scenarios), 4),
        "scenarios": details,
    }


def run_weight_sensitivity_and_cardinality_audit(
    planner: ProcessFirstSynthesisPlanner,
    eval_items: list[dict[str, Any]],
) -> dict[str, Any]:
    # Multi-component target mix (binary, ternary, quaternary oxides & thin films)
    targets = [
        ("BaTiO3", "bulk_powder"),
        ("SrTiO3", "bulk_powder"),
        ("LaFeO3", "bulk_powder"),
        ("LiCoO2", "bulk_powder"),
        ("YBa2Cu3O7", "bulk_powder"),
        ("BiFeO3", "bulk_powder"),
        ("ZnO", "thin_film"),
        ("Al2O3", "thin_film"),
        ("TiO2", "thin_film"),
        ("La0.7Sr0.3MnO3", "bulk_powder"),
        ("LiNi0.33Mn0.33Co0.33O2", "bulk_powder"),
        ("CaCu3Ti4O12", "bulk_powder"),
        ("Na0.5Bi0.5TiO3", "bulk_powder"),
        ("SrRuO3", "thin_film"),
        ("PbZr0.52Ti0.48O3", "bulk_powder"),
        ("MgAl2O4", "bulk_powder"),
    ]
    for ev in eval_items[:20]:
        targets.append((ev["target"], "bulk_powder"))

    # Deduplicate keeping order
    seen_t = set()
    unique_targets = []
    for t, fm in targets:
        if (t, fm) not in seen_t:
            seen_t.add((t, fm))
            unique_targets.append((t, fm))

    # 1. Baseline vs Weight Perturbations
    weight_configs: dict[str, dict[str, float]] = {
        "scale_0.25x": {k: v * 0.25 for k, v in DEFAULT_SCORE_WEIGHTS.items()},
        "scale_0.50x": {k: v * 0.50 for k, v in DEFAULT_SCORE_WEIGHTS.items()},
        "scale_2.00x": {k: v * 2.00 for k, v in DEFAULT_SCORE_WEIGHTS.items()},
        "scale_4.00x": {k: v * 4.00 for k, v in DEFAULT_SCORE_WEIGHTS.items()},
    }
    for key in DEFAULT_SCORE_WEIGHTS:
        w_hi = dict(DEFAULT_SCORE_WEIGHTS); w_hi[key] *= 1.5
        w_lo = dict(DEFAULT_SCORE_WEIGHTS); w_lo[key] *= 0.5
        weight_configs[f"{key}_plus50pct"] = w_hi
        weight_configs[f"{key}_minus50pct"] = w_lo

    base_plans = {}
    for t, fm in unique_targets:
        base_plans[(t, fm)] = planner.plan(t, desired_product_form=fm, top_k_precursors=8)

    sensitivity_summary = {}
    for cfg_name, w_cfg in weight_configs.items():
        top1_matches = 0
        taus = []
        for t, fm in unique_targets:
            b_res = base_plans[(t, fm)]
            p_res = planner.plan(t, desired_product_form=fm, top_k_precursors=8, score_weights=w_cfg)
            b_best = tuple(b_res["best_route"]["precursors"]) if b_res.get("best_route") else None
            p_best = tuple(p_res["best_route"]["precursors"]) if p_res.get("best_route") else None
            if b_best == p_best:
                top1_matches += 1
            b_scores = {tuple(r["precursors"]): r["combined_score"] for r in b_res["candidate_routes"]}
            p_scores = {tuple(r["precursors"]): r["combined_score"] for r in p_res["candidate_routes"]}
            common = sorted(set(b_scores) & set(p_scores))
            if len(common) >= 3:
                tau, _ = kendalltau([b_scores[c] for c in common], [p_scores[c] for c in common])
                if np.isfinite(tau):
                    taus.append(float(tau))
        sensitivity_summary[cfg_name] = {
            "top1_agreement": round(top1_matches / len(unique_targets), 4),
            "mean_kendall_tau": round(float(np.mean(taus)), 4) if taus else 1.0,
        }

    # 2. Precursor Cardinality-Bias Audit: unnormalized sum log P vs length-normalized log P_norm
    raw_ks, norm_ks = [], []
    raw_lp_k_pairs, norm_lp_k_pairs = [], []
    k_buckets_raw = []
    k_buckets_norm = []
    for t, fm in unique_targets:
        res_raw = planner.plan(t, desired_product_form=fm, top_k_precursors=8, length_normalize_neural=False)
        res_norm = planner.plan(t, desired_product_form=fm, top_k_precursors=8, length_normalize_neural=True)
        for r in res_raw["candidate_routes"]:
            raw_lp_k_pairs.append((r["neural_log_prob"], len(r["precursors"])))
        for r in res_norm["candidate_routes"]:
            norm_lp_k_pairs.append((r["neural_log_prob"], len(r["precursors"])))
        if res_raw.get("best_route"):
            k_buckets_raw.append(len(res_raw["best_route"]["precursors"]))
        if res_norm.get("best_route"):
            k_buckets_norm.append(len(res_norm["best_route"]["precursors"]))

    def _corr(pairs):
        if len(pairs) < 3:
            return 0.0
        a = np.array([x[0] for x in pairs], dtype=float)
        b = np.array([x[1] for x in pairs], dtype=float)
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return round(float(np.corrcoef(a, b)[0, 1]), 4)

    return {
        "n_targets": len(unique_targets),
        "weight_sensitivity": sensitivity_summary,
        "cardinality_bias_audit": {
            "unnormalized_sum_logP_vs_K_corr": _corr(raw_lp_k_pairs),
            "length_normalized_logP_vs_K_corr": _corr(norm_lp_k_pairs),
            "mean_top1_cardinality_unnormalized": round(float(np.mean(k_buckets_raw)), 3),
            "mean_top1_cardinality_normalized": round(float(np.mean(k_buckets_norm)), 3),
            "multi_component_gt2_top1_rate_unnormalized": round(sum(1 for x in k_buckets_raw if x >= 3) / max(len(k_buckets_raw), 1), 4),
            "multi_component_gt2_top1_rate_normalized": round(sum(1 for x in k_buckets_norm if x >= 3) / max(len(k_buckets_norm), 1), 4),
        },
    }


def run_process_graph_and_n30_audit(
    planner: ProcessFirstSynthesisPlanner,
    eval_items: list[dict[str, Any]],
) -> dict[str, Any]:
    dag_valid_cnt = 0
    n_steps_list = []
    n_thermal_list = []
    n_accepted = 0
    proposal_flagged = 0
    has_ramp_and_state = 0

    for ev in eval_items:
        res = planner.plan(ev["target"], desired_product_form="bulk_powder", top_k_precursors=6)
        best = res.get("best_route")
        if res.get("status") == "RECOMMENDED":
            n_accepted += 1
        if res.get("artifact_classification") == "physically_screened_synthesis_route_proposal" and res.get("executable_protocol_verified") is False:
            proposal_flagged += 1
        if best and best.get("process_graph"):
            pg = best["process_graph"]
            if pg.get("dag_valid"):
                dag_valid_cnt += 1
            n_steps_list.append(pg["n_steps"])
            n_thermal_list.append(pg["n_thermal_cycles"])
            if all("ramp_rate_C_per_min" in n and "output_material_state" in n and "equipment" in n for n in pg["nodes"]):
                has_ramp_and_state += 1

    # Also inspect thin-film DAG coverage (PLD, Sputter, ALD, MBE)
    tf_examples = []
    for tgt, ov in [("SrTiO3", "pulsed_laser_deposition"), ("ZnO", "sputter_deposition"), ("Al2O3", "atomic_layer_deposition"), ("GaAs", "molecular_beam_epitaxy")]:
        res = planner.plan(tgt, override_method_family=ov, desired_product_form="thin_film", top_k_precursors=4)
        best = res.get("best_route")
        pg = best.get("process_graph") if best else None
        tf_examples.append({
            "target": tgt,
            "method": ov,
            "status": res["status"],
            "dag_valid": pg.get("dag_valid") if pg else False,
            "n_steps": pg.get("n_steps") if pg else 0,
            "ordered_operations": pg.get("ordered_operations") if pg else [],
        })

    n = len(eval_items)
    return {
        "n30_total": n,
        "n30_accepted_stoichiometrically_conserved": n_accepted,
        "n30_dag_valid_rate": round(dag_valid_cnt / max(n, 1), 4),
        "n30_full_ramp_state_equipment_rate": round(has_ramp_and_state / max(n, 1), 4),
        "n30_mean_steps": round(float(np.mean(n_steps_list)), 2) if n_steps_list else 0.0,
        "n30_mean_thermal_cycles": round(float(np.mean(n_thermal_list)), 2) if n_thermal_list else 0.0,
        "n30_route_proposal_terminology_rate": round(proposal_flagged / max(n, 1), 4),
        "thin_film_dag_probes": tf_examples,
    }


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_DIR / "process_predictor.pt")
    sel = ProcessPrecursorSelector.load(CKPT_DIR / "process_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, sel)

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))

    log.info("Running Audit 1: Constraint Propagation across Stage 1 & Stage 2...")
    c_prop = run_constraint_propagation_audit(proc_pred, sel, planner)

    log.info("Running Audit 2: Weight Sensitivity & Cardinality-Bias Elimination...")
    score_audit = run_weight_sensitivity_and_cardinality_audit(planner, ev)

    log.info("Running Audit 3: Ordered Process DAG & N=30 Sanity Check...")
    dag_audit = run_process_graph_and_n30_audit(planner, ev)

    report = {
        "execution_time_s": round(time.time() - t0, 2),
        "weakness_1_constraint_propagation": c_prop,
        "weakness_2_scoring_and_cardinality": score_audit,
        "weakness_3_process_graph_and_n30": dag_audit,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved architectural upgrades audit to %s", OUT_PATH)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
