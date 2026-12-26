"""Generate Publication Showcase Bundle for Items 1, 3, and 4:
  1. End-to-End Synthesis Planning Demonstrations (full Stage 1 -> Stage 2 -> Stage 3 -> DAG)
  3. Same-Composition, Different-Processing-Method Comparisons (`ZnO`, `TiO2`, `BaTiO3`)
  4. Physical Mechanism Breakdown of Why Process Conditioning & Physics Improve Admissibility
     on the Paired Unseen Test Cohort (`N=220`).

Outputs:
  - reports/validation/publication_showcase_bundle.json
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("publication_showcase")

CKPT_PF = CHECKPOINT_DIR / "process_first"
CKPT_MATCHED = CHECKPOINT_DIR / "matched_partition"
OUT_JSON = REPORTS_DIR / "validation" / "publication_showcase_bundle.json"


def _summarize_plan(res: dict[str, Any]) -> dict[str, Any]:
    s1 = res.get("stage1_process_prediction") or {}
    best = res.get("best_route") or {}
    pr = best.get("physics_report") or {}
    pg = best.get("process_graph") or {}
    return {
        "target": res.get("target"),
        "status": res.get("status"),
        "abstained": bool(res.get("abstained", False)),
        "abstention_reasons": res.get("abstention_reasons", []),
        "stage1_method": s1.get("method_family"),
        "stage1_method_prob": round(float((s1.get("method_probabilities") or {}).get(s1.get("method_family", ""), 0.0)), 4) if s1 else None,
        "stage1_T_C": round(float(s1["primary_temperature_C"]), 1) if s1.get("primary_temperature_C") is not None else None,
        "stage1_P_mtorr": s1.get("growth_pressure_mtorr"),
        "stage1_atm": s1.get("atmosphere_kind"),
        "best_method": best.get("method_family"),
        "best_precursors": best.get("precursors"),
        "raw_top1_precursors": (res.get("raw_proposal_top1") or {}).get("precursors"),
        "raw_top1_accepted": (res.get("raw_proposal_top1") or {}).get("accepted"),
        "best_T_C": best.get("T_C"),
        "temp_recommendation": pr.get("temperature_recommendation"),
        "best_pressure_mtorr": best.get("pressure_mtorr"),
        "best_atmosphere": best.get("atmosphere_kind"),
        "best_containment": best.get("containment_kind"),
        "accepted": best.get("accepted"),
        "conditionally_accepted": best.get("conditionally_accepted"),
        "conservation_status": best.get("conservation_status"),
        "delta_G_eff_kJ_mol": pr.get("delta_G_eff_kJ_mol"),
        "homologous_T_over_Tm": pr.get("homologous_T_over_Tm"),
        "thermo_tier": pr.get("thermo_tier"),
        "redox_resolution": (pr.get("redox") or {}).get("oxidation_state_resolution"),
        "redox_coverage": (pr.get("redox") or {}).get("coverage_status"),
        "normalized_phi": pr.get("normalized_phi"),
        "hard_constraints_g": pr.get("hard_constraints_g"),
        "combined_score": round(float(best["combined_score"]), 4) if best.get("combined_score") is not None else None,
        "physics_score": round(float(best["physics_score"]), 4) if best.get("physics_score") is not None else None,
        "rejection_reasons": best.get("rejection_reasons", []),
        "dag_valid": pg.get("dag_valid"),
        "n_dag_steps": len(pg.get("nodes") or []),
        "dag_operations": [n.get("operation") for n in (pg.get("nodes") or [])],
        "n_candidates_evaluated": len(res.get("candidate_routes") or []),
        "top3_candidates": [
            {
                "precursors": c.get("precursors"),
                "combined_score": round(float(c["combined_score"]), 4),
                "neural_log_prob": round(float(c["neural_log_prob"]), 4),
                "physics_score": round(float(c["physics_score"]), 4),
                "accepted": c.get("accepted"),
                "conditionally_accepted": c.get("conditionally_accepted"),
                "rejection_reasons": c.get("rejection_reasons"),
            }
            for c in (res.get("candidate_routes") or [])[:3]
        ],
    }


def run_demos(planner: ProcessFirstSynthesisPlanner) -> list[dict[str, Any]]:
    log.info("1/3 Running end-to-end synthesis planning demonstrations...")
    specs = [
        {
            "demo_id": "DEMO_1_BaTiO3_Bulk_Powder",
            "kwargs": {"target": "BaTiO3", "desired_product_form": "bulk_powder"},
        },
        {
            "demo_id": "DEMO_2_LiFePO4_Inert_Olivine",
            "kwargs": {"target": "LiFePO4", "desired_product_form": "bulk_powder", "atmosphere_kind": "inert"},
        },
        {
            "demo_id": "DEMO_3_SrTiO3_PLD_Epitaxial_Film",
            "kwargs": {
                "target": "SrTiO3",
                "desired_product_form": "epitaxial_thin_film",
                "override_method_family": NOMADMethodFamily.PULSED_LASER_DEPOSITION.value,
                "substrate_material": "Al2O3",
                "pressure_mtorr": 50.0,
            },
        },
        {
            "demo_id": "DEMO_4_TiO2_Hydrothermal_OOD_Abstention",
            "kwargs": {"target": "TiO2", "desired_product_form": "hydrothermal"},
        },
    ]
    out = []
    for sp in specs:
        res = planner.plan(**sp["kwargs"])
        out.append({"demo_id": sp["demo_id"], "query": sp["kwargs"], "result": _summarize_plan(res)})
    return out


def run_same_composition_method_comparisons(planner: ProcessFirstSynthesisPlanner) -> dict[str, Any]:
    log.info("2/3 Running same-composition, different-processing-method comparisons...")
    targets = ["ZnO", "TiO2", "BaTiO3"]
    modes = [
        ("bulk_solid_state", {"desired_product_form": "bulk_powder", "override_method_family": "bulk_solid_state"}),
        ("pulsed_laser_deposition", {"desired_product_form": "thin_film", "override_method_family": "pulsed_laser_deposition", "substrate_material": "Al2O3"}),
        ("sputter_deposition", {"desired_product_form": "thin_film", "override_method_family": "sputter_deposition", "substrate_material": "SiO2"}),
        ("molecular_beam_epitaxy", {"desired_product_form": "thin_film", "override_method_family": "molecular_beam_epitaxy", "substrate_material": "SrTiO3"}),
        ("atomic_layer_deposition", {"desired_product_form": "thin_film", "override_method_family": "atomic_layer_deposition", "substrate_material": "Si"}),
        ("hydrothermal_OOD", {"desired_product_form": "hydrothermal"}),
    ]
    out: dict[str, list[dict[str, Any]]] = {}
    for tgt in targets:
        rows = []
        for lbl, kw in modes:
            res = planner.plan(target=tgt, **kw)
            summ = _summarize_plan(res)
            summ["mode_label"] = lbl
            rows.append(summ)
        out[tgt] = rows
    return out


def run_physical_admissibility_mechanism_audit(
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    log.info("3/3 Quantifying physical failure mechanisms explaining admissibility gains (N=220 unseen)...")
    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    f_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    f_red = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    records, _, _, test_idx = build_unified_training_records(f_dois, f_red)

    rng = np.random.default_rng(42)
    te_sample = [records[int(i)] for i in rng.choice(test_idx, size=min(220, len(test_idx)), replace=False)]

    elem_sel = ElementSelectorModel.load(CKPT_MATCHED / "element_selector")
    qxgb_T = QuantileXGB.load(CKPT_MATCHED / "conditions" / "xgb_T_C.json")

    rej_counts: dict[str, Counter] = {
        "PrecursorFirst_Matched": Counter(),
        "MethodAgnostic": Counter(),
        "Stage2NoPhysics_B": Counter(),
        "ProcessFirst_D": Counter(),
    }
    admissible: dict[str, list[bool]] = {k: [] for k in rej_counts}
    method_ok: dict[str, list[bool]] = {k: [] for k in rej_counts}
    discord_pf_wins = Counter()
    discord_ma_wins = Counter()
    discord_b_wins = Counter()

    for rec in te_sample:
        tgt = str(rec["target_material"])
        mf = str(rec["method_family"])

        # PrecursorFirst_Matched
        try:
            es_p = list(elem_sel.predict(tgt, k=1).candidates[0].precursors)
            xr = reaction_features(tgt, tuple(es_p)).reshape(1, -1)
            t_es = float(qxgb_T.predict_raw(xr)[0][0, 1])
            rep_es = build_process_physical_representation(tgt, es_p, "bulk_solid_state", t_es, 360.0)
            ok_pf = bool(rep_es.accepted or rep_es.conditionally_accepted)
            rej_pf = list(rep_es.rejection_reasons)
            mok_pf = ("bulk_solid_state" == mf)
        except Exception:
            ok_pf = False
            rej_pf = ["MODEL_EXCEPTION"]
            mok_pf = False
        admissible["PrecursorFirst_Matched"].append(ok_pf)
        method_ok["PrecursorFirst_Matched"].append(mok_pf)
        for rr in rej_pf:
            rej_counts["PrecursorFirst_Matched"][rr] += 1

        # Stage1 prediction for MethodAgnostic & Stage2NoPhysics_B
        s1 = proc_pred.predict(tgt, desired_product_form=rec["product_form"])
        cands_ma = agn_sel.predict_sets(tgt, mf, s1.primary_temperature_C, s1.growth_pressure_mtorr, k=1)
        ma_p = list(cands_ma[0].precursors) if cands_ma else []
        rep_ma = build_process_physical_representation(tgt, ma_p, mf, s1.primary_temperature_C, s1.primary_duration_min, s1.growth_pressure_mtorr, s1.atmosphere_kind, stage1_pred=s1)
        ok_ma = bool(rep_ma.accepted or rep_ma.conditionally_accepted)
        admissible["MethodAgnostic"].append(ok_ma)
        method_ok["MethodAgnostic"].append(s1.method_family == mf)
        for rr in rep_ma.rejection_reasons:
            rej_counts["MethodAgnostic"][rr] += 1

        cands_b = cond_sel.predict_sets(tgt, s1.method_family, s1.primary_temperature_C, s1.growth_pressure_mtorr, k=1)
        b_p = list(cands_b[0].precursors) if cands_b else []
        rep_b = build_process_physical_representation(tgt, b_p, s1.method_family, s1.primary_temperature_C, s1.primary_duration_min, s1.growth_pressure_mtorr, s1.atmosphere_kind, stage1_pred=s1)
        ok_b = bool(rep_b.accepted or rep_b.conditionally_accepted)
        admissible["Stage2NoPhysics_B"].append(ok_b)
        method_ok["Stage2NoPhysics_B"].append(s1.method_family == mf)
        for rr in rep_b.rejection_reasons:
            rej_counts["Stage2NoPhysics_B"][rr] += 1

        res_d = planner.plan(tgt, desired_product_form=rec["product_form"], top_k_precursors=5)
        best_d = res_d.get("best_route") or {}
        ok_d = bool(best_d and (best_d.get("accepted") or best_d.get("conditionally_accepted")))
        admissible["ProcessFirst_D"].append(ok_d)
        method_ok["ProcessFirst_D"].append(best_d.get("method_family") == mf)
        for rr in (best_d.get("rejection_reasons") or []):
            rej_counts["ProcessFirst_D"][rr] += 1

        if ok_d and not ok_pf:
            if not mok_pf and best_d.get("method_family") == mf:
                discord_pf_wins["corrected_process_family_e.g._thin_film_vs_ceramic"] += 1
            for rr in rej_pf:
                discord_pf_wins[f"resolved_{rr}"] += 1
        if ok_d and not ok_ma:
            for rr in rep_ma.rejection_reasons:
                discord_ma_wins[f"resolved_{rr}"] += 1
        if ok_d and not ok_b:
            for rr in rep_b.rejection_reasons:
                discord_b_wins[f"resolved_{rr}"] += 1

    return {
        "n_paired": len(te_sample),
        "admissible_rates": {k: round(float(np.mean(v)), 4) for k, v in admissible.items()},
        "method_accuracy_rates": {k: round(float(np.mean(v)), 4) for k, v in method_ok.items()},
        "rejection_reason_counts": {k: dict(v.most_common()) for k, v in rej_counts.items()},
        "discordant_wins_ProcessFirst_over_PrecursorFirst_Matched": {
            "total_wins": sum(1 for d, a in zip(admissible["ProcessFirst_D"], admissible["PrecursorFirst_Matched"]) if d and not a),
            "mechanisms_resolved": dict(discord_pf_wins.most_common()),
        },
        "discordant_wins_ProcessFirst_over_MethodAgnostic": {
            "total_wins": sum(1 for d, a in zip(admissible["ProcessFirst_D"], admissible["MethodAgnostic"]) if d and not a),
            "mechanisms_resolved": dict(discord_ma_wins.most_common()),
        },
        "discordant_wins_ProcessFirst_over_Stage2NoPhysics_B": {
            "total_wins": sum(1 for d, a in zip(admissible["ProcessFirst_D"], admissible["Stage2NoPhysics_B"]) if d and not a),
            "mechanisms_resolved": dict(discord_b_wins.most_common()),
        },
    }


def main() -> None:
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_PF / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_PF / "process_precursor_selector.pt")
    agn_sel = ProcessPrecursorSelector.load(CKPT_PF / "agnostic_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    demos = run_demos(planner)
    method_cmp = run_same_composition_method_comparisons(planner)
    mech = run_physical_admissibility_mechanism_audit(proc_pred, cond_sel, agn_sel, planner)

    bundle = {
        "execution_time_s": round(time.time() - t0, 2),
        "end_to_end_demonstrations": demos,
        "same_composition_different_method_comparison": method_cmp,
        "physical_admissibility_mechanism_audit": mech,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    log.info("Saved publication showcase bundle to %s (%.1fs)", OUT_JSON, time.time() - t0)


if __name__ == "__main__":
    main()
