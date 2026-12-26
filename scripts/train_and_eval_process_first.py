"""Train and Evaluate the Process-First -> Precursor-Second -> Equation-Physics Pipeline.

Strictly enforces zero data leakage:
  - Excludes all DOIs and reduced targets from `ablation_frozen_eval_set_n30.json`
    from training and validation splits.
  - Groups remaining records deterministically by DOI / composition key into train/val/test.

Trains:
  1. Stage 1 `ProcessProtocolPredictor` (predicts NOMADMethodFamily, atmosphere,
     operation sequence flags from `op_sequence`, T_C, pre_T_C, duration, pressure, GPC).
  2. Stage 2 `ProcessPrecursorSelector` (conditioned on Stage 1 method & (T, P))
     vs an identically trained Method-Agnostic baseline (`method_agnostic=True`).

Evaluates:
  - Held-out test accuracy across bulk & thin-film method families + ablation gain.
  - Frozen N=30 benchmark thermodynamic coverage, process conditions, & precursors.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
    parse_process_precursor_elements,
    train_process_precursor_selector,
)
from synthesis_planner.models.process.process_predictor import (
    ATMOSPHERE_CLASSES,
    METHOD_FAMILIES,
    METHOD_TO_IDX,
    PROTOCOL_OP_NAMES,
    ProcessProtocolPredictor,
    normalize_atmosphere_label,
    train_process_predictor,
)
from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, REPORTS_DIR
from synthesis_planner.physics.thermodynamics.solution_thermo import evaluate_process_physics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("train_process_first")


def _extract_ops_flags(op_seq: Any) -> list[float] | None:
    if op_seq is None or not hasattr(op_seq, "__len__") or len(op_seq) == 0:
        return None
    ops = [str(o) for o in op_seq]
    n_heat = sum(1 for o in ops if o == "Heating")
    return [
        1.0 if n_heat >= 2 else 0.0,                                       # pre_calcination
        1.0 if ("Mixing" in ops or "LiquidGrinding" in ops) else 0.0,      # mechanical_mixing
        1.0 if ("SolutionMixing" in ops or "Drying" in ops) else 0.0,      # solution_mixing
        1.0 if "Shaping" in ops else 0.0,                                  # shaping_pellet
        1.0 if "Purification" in ops else 0.0,                             # purification
        1.0 if "Cooling" in ops else 0.0,                                  # cooling_stage
    ]


def build_unified_training_records(
    frozen_dois: set[str],
    frozen_reduced: set[str],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Load `nomad_unified_processes.parquet` enriched with `records.parquet` ops."""
    nomad_path = PROCESSED_DIR / "nomad_unified_processes.parquet"
    rec_path = PROCESSED_DIR / "records.parquet"

    df = pd.read_parquet(nomad_path)
    # Enrich solid-state records with op_sequence & first_heating_T_C from records.parquet
    ss_ops: dict[str, dict[str, Any]] = {}
    if rec_path.exists():
        rdf = pd.read_parquet(rec_path, columns=["record_id", "op_sequence", "first_heating_T_C", "n_heating_ops"])
        for row in rdf.to_dict("records"):
            rid = f"SS_{row['record_id']}"
            ss_ops[rid] = {
                "ops": _extract_ops_flags(row.get("op_sequence")),
                "first_T": float(row["first_heating_T_C"]) if pd.notna(row.get("first_heating_T_C")) else None,
            }

    records: list[dict[str, Any]] = []
    train_indices, val_indices, test_indices = [], [], []
    excluded_count = 0

    for row in df.to_dict("records"):
        target = str(row.get("target_material") or "").strip()
        if not target:
            continue
        parsed, _ = try_parse(target)
        if parsed is None:
            continue
        doi_url = str(row.get("source_doi_or_url") or "")
        doi_clean = doi_url.replace("https://doi.org/", "").strip().lower()
        if (doi_clean and doi_clean in frozen_dois) or (parsed.reduced in frozen_reduced):
            excluded_count += 1
            continue

        pid = str(row.get("process_id") or "")
        ops_info = ss_ops.get(pid)
        precs_raw = row.get("precursor_names")
        precs = [str(p).strip() for p in list(precs_raw)] if precs_raw is not None and len(precs_raw) > 0 else []

        rec = {
            "process_id": pid,
            "source_database": str(row.get("source_database") or ""),
            "target_material": target,
            "reduced_target": parsed.reduced,
            "method_family": str(row.get("method_family") or "bulk_solid_state"),
            "product_form": str(row.get("product_form") or "unknown"),
            "atmosphere_kind": str(row.get("atmosphere_kind") or "unspecified"),
            "primary_temperature_C": float(row["primary_temperature_C"]) if pd.notna(row.get("primary_temperature_C")) else None,
            "pre_heating_temperature_C": ops_info["first_T"] if ops_info else None,
            "primary_duration_min": float(row["primary_duration_min"]) if pd.notna(row.get("primary_duration_min")) else None,
            "growth_pressure_mtorr": float(row["growth_pressure_mtorr"]) if pd.notna(row.get("growth_pressure_mtorr")) else None,
            "growth_per_cycle_A": float(row["growth_per_cycle_A"]) if pd.notna(row.get("growth_per_cycle_A")) else None,
            "ops_flags": ops_info["ops"] if ops_info else None,
            "precursor_names": precs,
            "group_key": doi_clean if doi_clean else parsed.reduced,
        }

        idx = len(records)
        records.append(rec)
        # Stratify split hash by group_key + method_family so thin-film papers & bulk papers split cleanly 80/10/10
        h = int(hashlib.sha256(f"{rec['method_family']}::{rec['group_key']}".encode("utf-8")).hexdigest(), 16) % 10
        if h < 8:
            train_indices.append(idx)
        elif h == 8:
            val_indices.append(idx)
        else:
            test_indices.append(idx)

    log.info(
        "Built %d usable records (excluded %d matching N=30 frozen benchmark). Split: train=%d, val=%d, test=%d",
        len(records), excluded_count, len(train_indices), len(val_indices), len(test_indices),
    )
    return records, np.array(train_indices, dtype=np.int64), np.array(val_indices, dtype=np.int64), np.array(test_indices, dtype=np.int64)


def evaluate_stage1(predictor: ProcessProtocolPredictor, records: list[dict[str, Any]], test_idx: np.ndarray) -> dict[str, Any]:
    y_true_m, y_pred_blind, y_pred_form = [], [], []
    t_errs_bulk, t_errs_tf = [], []
    atm_true, atm_pred = [], []
    ops_true, ops_pred = [], []

    for idx in test_idx:
        r = records[int(idx)]
        m_true = METHOD_TO_IDX.get(r["method_family"], -1)
        if m_true < 0:
            continue
        p_blind = predictor.predict(r["target_material"], desired_product_form="unknown")
        p_form = predictor.predict(r["target_material"], desired_product_form=r["product_form"])

        y_true_m.append(m_true)
        y_pred_blind.append(METHOD_TO_IDX[p_blind.method_family])
        y_pred_form.append(METHOD_TO_IDX[p_form.method_family])

        if r["primary_temperature_C"] is not None:
            err = abs(p_form.primary_temperature_C - r["primary_temperature_C"])
            if r["method_family"] == "bulk_solid_state":
                t_errs_bulk.append(err)
            else:
                t_errs_tf.append(err)

        a_idx = normalize_atmosphere_label(r["atmosphere_kind"], r["method_family"])
        if a_idx >= 0:
            atm_true.append(a_idx)
            atm_pred.append(ATMOSPHERE_CLASSES.index(p_form.atmosphere_kind))

        if r["ops_flags"] is not None:
            ops_true.append(r["ops_flags"])
            ops_pred.append([1.0 if p_form.operation_probabilities[name] >= 0.5 else 0.0 for name in PROTOCOL_OP_NAMES])

    per_method_acc = {}
    yt = np.array(y_true_m)
    ypb = np.array(y_pred_blind)
    ypf = np.array(y_pred_form)
    for m_name, m_id in METHOD_TO_IDX.items():
        mask = yt == m_id
        if mask.any():
            per_method_acc[m_name] = {
                "n": int(mask.sum()),
                "blind_acc": round(float((ypb[mask] == m_id).mean()), 4),
                "form_acc": round(float((ypf[mask] == m_id).mean()), 4),
            }

    ops_acc = {}
    if ops_true:
        ot = np.array(ops_true)
        op = np.array(ops_pred)
        for j, name in enumerate(PROTOCOL_OP_NAMES):
            ops_acc[name] = {
                "acc": round(float((ot[:, j] == op[:, j]).mean()), 4),
                "f1": round(float(f1_score(ot[:, j], op[:, j], zero_division=0)), 4),
            }

    return {
        "n_test": len(y_true_m),
        "blind_method_accuracy": round(float((yt == ypb).mean()), 4),
        "blind_method_macro_f1": round(float(f1_score(yt, ypb, average="macro", zero_division=0)), 4),
        "form_cond_method_accuracy": round(float((yt == ypf).mean()), 4),
        "form_cond_method_macro_f1": round(float(f1_score(yt, ypf, average="macro", zero_division=0)), 4),
        "per_method_accuracy": per_method_acc,
        "temp_mae_bulk_C": round(float(np.mean(t_errs_bulk)), 1) if t_errs_bulk else None,
        "temp_mae_thin_film_C": round(float(np.mean(t_errs_tf)), 1) if t_errs_tf else None,
        "atmosphere_accuracy": round(float((np.array(atm_true) == np.array(atm_pred)).mean()), 4) if atm_true else None,
        "operation_prediction": ops_acc,
    }


def evaluate_stage2_ablation(
    cond_selector: ProcessPrecursorSelector,
    agnostic_selector: ProcessPrecursorSelector,
    records: list[dict[str, Any]],
    test_idx: np.ndarray,
    max_bulk_eval: int = 800,
) -> dict[str, Any]:
    """Compare Process-Conditioned vs Method-Agnostic precursor selection across all regimes."""
    # Evaluate ALL thin-film test records with precursors + deterministic subsample of bulk test records
    tf_idx = [int(i) for i in test_idx if records[int(i)]["method_family"] != "bulk_solid_state" and records[int(i)]["precursor_names"]]
    bulk_idx = [int(i) for i in test_idx if records[int(i)]["method_family"] == "bulk_solid_state" and records[int(i)]["precursor_names"]][:max_bulk_eval]
    eval_indices = tf_idx + bulk_idx

    # Group ground truth sets by (method_family, reduced_target) so multimodal precursor choices are scored fairly
    gt_sets: dict[tuple[str, str], list[set[str]]] = defaultdict(list)
    eval_items: list[tuple[str, str, str, float | None, float | None, set[str]]] = []
    for i in eval_indices:
        r = records[i]
        # Clean parseable precursor tokens for set comparison
        norm_p = {
            cp
            for p in r["precursor_names"]
            if (cp := canonicalize_process_precursor(str(p))) and parse_process_precursor_elements(cp) is not None
        }
        if not norm_p:
            continue
        key = (r["method_family"], r["reduced_target"])
        gt_sets[key].append(norm_p)
        eval_items.append((r["method_family"], r["target_material"], r["reduced_target"], r["primary_temperature_C"], r["growth_pressure_mtorr"], norm_p))

    def _run_model(sel: ProcessPrecursorSelector) -> dict[str, Any]:
        by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"top1": [], "top5": [], "recall": []})
        for mf, target, red, tc, pm, gt in eval_items:
            cands = sel.predict_sets(target, method_family=mf, T_C=tc, pressure_mtorr=pm, k=5)
            pred_sets = [set(c.precursors) for c in cands]
            all_gts = gt_sets[(mf, red)]
            hit1 = 1.0 if (pred_sets and any(pred_sets[0] == g for g in all_gts)) else 0.0
            hit5 = 1.0 if any(any(ps == g for g in all_gts) for ps in pred_sets) else 0.0
            rec = max((len(pred_sets[0] & g) / max(len(g), 1) for g in all_gts), default=0.0) if pred_sets else 0.0
            bucket = "thin_film_overall" if mf != "bulk_solid_state" else "bulk_solid_state"
            for b in (mf, bucket):
                by_method[b]["top1"].append(hit1)
                by_method[b]["top5"].append(hit5)
                by_method[b]["recall"].append(rec)

        summary = {}
        for k, d in by_method.items():
            summary[k] = {
                "n": len(d["top1"]),
                "top1_exact": round(float(np.mean(d["top1"])), 4),
                "top5_exact": round(float(np.mean(d["top5"])), 4),
                "top1_recall": round(float(np.mean(d["recall"])), 4),
            }
        return summary

    return {
        "process_conditioned": _run_model(cond_selector),
        "method_agnostic_baseline": _run_model(agnostic_selector),
    }


def evaluate_frozen_n30(planner: ProcessFirstSynthesisPlanner) -> dict[str, Any]:
    """Run Process-First + Convex-Hull Thermodynamics evaluation on held-out N=30 benchmark."""
    eval_path = REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json"
    ev = json.load(open(eval_path, "r", encoding="utf-8"))

    hull_covered = 0
    exact_dft = 0
    exact_prec_top1 = 0
    exact_prec_top5 = 0
    prec_recalls = []
    t_errors = []
    physics_balanced = 0

    rows = []
    for x in ev:
        target = x["target"]
        gt_p = set(x["truth_precursors"])
        gt_T = float(x["truth_T_C"])

        # Known-precursor convex-hull thermo check
        known_phys = evaluate_process_physics(
            target=target,
            precursors=x["truth_precursors"],
            T_C=gt_T,
            atmosphere_kind="air" if "O" in target else "inert_argon",
        )
        if known_phys["delta_G_eff_kJ_mol"] is not None:
            hull_covered += 1
        if known_phys["target_thermo"]["status"] == "exact_dft":
            exact_dft += 1

        # Blind Process-First -> Precursor-Second -> Physics re-ranked plan
        plan = planner.plan(target=target, desired_product_form="bulk_powder", top_k_precursors=5)
        best = plan["best_route"]
        cands = plan["candidate_routes"]

        pred_sets = [set(c["precursors"]) for c in cands]
        if pred_sets and pred_sets[0] == gt_p:
            exact_prec_top1 += 1
        if any(ps == gt_p for ps in pred_sets):
            exact_prec_top5 += 1
        if pred_sets:
            prec_recalls.append(len(pred_sets[0] & gt_p) / max(len(gt_p), 1))
        else:
            prec_recalls.append(0.0)

        if best:
            t_errors.append(abs(best["T_C"] - gt_T))
            if best["physics_report"].get("balanced_ok"):
                physics_balanced += 1

        rows.append({
            "qid": x["qid"],
            "target": target,
            "known_thermo_status": known_phys["target_thermo"]["status"],
            "known_dG_eff_kJ": known_phys["delta_G_eff_kJ_mol"],
            "pred_method": best["method_family"] if best else None,
            "pred_T_C": best["T_C"] if best else None,
            "truth_T_C": gt_T,
            "pred_precursors": best["precursors"] if best else [],
            "truth_precursors": x["truth_precursors"],
            "top1_match": bool(pred_sets and pred_sets[0] == gt_p),
            "top5_match": any(ps == gt_p for ps in pred_sets),
        })

    return {
        "n_targets": len(ev),
        "known_precursor_thermo_coverage": f"{hull_covered}/{len(ev)}",
        "prior_exact_dft_only_coverage": f"{exact_dft}/{len(ev)}",
        "blind_process_first_top1_exact": round(exact_prec_top1 / len(ev), 4),
        "blind_process_first_top5_exact": round(exact_prec_top5 / len(ev), 4),
        "blind_process_first_mean_recall": round(float(np.mean(prec_recalls)), 4),
        "process_temp_mae_C": round(float(np.mean(t_errors)), 1) if t_errors else None,
        "balanced_route_rate": round(physics_balanced / len(ev), 4),
        "per_target": rows,
    }


def main():
    t0 = time.time()
    ev_path = REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json"
    ev = json.load(open(ev_path, "r", encoding="utf-8"))
    frozen_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    frozen_reduced = set()
    for x in ev:
        p, _ = try_parse(x["target"])
        if p:
            frozen_reduced.add(p.reduced)

    records, train_idx, val_idx, test_idx = build_unified_training_records(frozen_dois, frozen_reduced)

    log.info("=== Training Stage 1: ProcessProtocolPredictor (Process-First) ===")
    proc_pred, stage1_train_info = train_process_predictor(records, train_idx, val_idx, epochs=20, batch_size=512)
    ckpt_dir = CHECKPOINT_DIR / "process_first"
    proc_pred.save(ckpt_dir / "process_predictor.pt")

    log.info("=== Evaluating Stage 1 on Held-Out Test Split ===")
    stage1_eval = evaluate_stage1(proc_pred, records, test_idx)
    log.info("Stage 1 eval: %s", json.dumps({k: v for k, v in stage1_eval.items() if k != "per_method_accuracy"}))

    log.info("=== Training Stage 2: Process-Conditioned vs Method-Agnostic Precursor Selectors ===")
    cond_sel, stage2_cond_info = train_process_precursor_selector(records, train_idx, val_idx, epochs=25, batch_size=512, method_agnostic=False)
    cond_sel.save(ckpt_dir / "process_precursor_selector.pt")

    agnostic_sel, stage2_agn_info = train_process_precursor_selector(records, train_idx, val_idx, epochs=25, batch_size=512, method_agnostic=True)
    agnostic_sel.save(ckpt_dir / "agnostic_precursor_selector.pt")

    log.info("=== Running Stage 2 Ablation (Process-First vs Unconditioned) ===")
    stage2_ablation = evaluate_stage2_ablation(cond_sel, agnostic_sel, records, test_idx)

    log.info("=== Evaluating Joint Process-First Planner & Convex-Hull Physics on N=30 Frozen Set ===")
    planner = ProcessFirstSynthesisPlanner(process_predictor=proc_pred, precursor_selector=cond_sel)
    n30_eval = evaluate_frozen_n30(planner)

    # Also test counterfactual multi-process predictions on classic materials (e.g. BaTiO3, ZnO, Al2O3, TiN)
    counterfactual_demos = {}
    for demo_target in ("BaTiO3", "Al2O3", "ZnO", "SrTiO3"):
        counterfactual_demos[demo_target] = {
            mf: [c.to_dict() for c in cond_sel.predict_sets(demo_target, method_family=mf, k=2)]
            for mf in ("bulk_solid_state", "atomic_layer_deposition", "pulsed_laser_deposition", "sputter_deposition", "molecular_beam_epitaxy")
        }

    report = {
        "total_time_s": round(time.time() - t0, 2),
        "dataset_counts": {
            "total_usable": len(records),
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "stage1_train_info": stage1_train_info,
        "stage1_test_evaluation": stage1_eval,
        "stage2_cond_train_info": stage2_cond_info,
        "stage2_agnostic_train_info": stage2_agn_info,
        "stage2_ablation": stage2_ablation,
        "frozen_n30_evaluation": n30_eval,
        "counterfactual_process_conditioning_demos": counterfactual_demos,
    }
    out_path = REPORTS_DIR / "ml" / "process_first_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info("Complete evaluation written to %s", out_path)


if __name__ == "__main__":
    main()
