"""Integrated Benchmark: Preserved Generative Models + Shared Physics + Process Representations.

Evaluates the integrated `ProcessFirstSynthesisPlanner` (backed by frozen generative models,
shared math physics, restored containment/calcination/redox/kinetics/cooling/conservation,
and typed process-specific physical representations) across:
  1. Controlled 7-Intervention Process-Environment Sensitivity (including substrate, atmosphere,
     pressure decoupled Neural vs Physics, precursor availability, and 'epitaxial_film').
  2. Four-Configuration Attribution (A/B/C/D) on Held-Out Multi-Process Test Split (n=975) & N=30.
  3. 9-Component Protocol Re-Run (`N=30`) comparing:
     - Earlier Planner (Exp A/B/C)
     - Previous Naive Process-First
     - Integrated Process-Specific Representation Planner (raw proposal vs conservation-gated accepted).
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import (
    ProcessFirstSynthesisPlanner,
    canonicalize_product_form,
)
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
    parse_process_precursor_elements,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.physics.process_representations import build_process_physical_representation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("eval_integrated")

CKPT_DIR = CHECKPOINT_DIR / "process_first"
EVAL_SET_PATH = REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json"
MANIFEST_PATH = REPORTS_DIR / "benchmark" / "provenance_repaired_manifest_n30.json"
RAW_GT_PATH = Path("scratch/raw_ground_truth_30.json")
OLD_PROTO_PATH = REPORTS_DIR / "benchmark" / "protocol_level_evaluation_results.json"
PREV_SENS_PATH = REPORTS_DIR / "benchmark" / "process_sensitivity_and_protocol_benchmark.json"
OUT_JSON_PATH = REPORTS_DIR / "benchmark" / "integrated_process_representations_benchmark.json"


def run_interventions(planner: ProcessFirstSynthesisPlanner, proc_pred: ProcessProtocolPredictor, cond_sel: ProcessPrecursorSelector) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. Product form (bulk_powder vs epitaxial_film -> thin_film)
    i1 = []
    for t in ("SrTiO3", "ZnO", "BaTiO3", "Al2O3"):
        rb = planner.plan(t, desired_product_form="bulk_powder", top_k_precursors=5)
        rf = planner.plan(t, desired_product_form="epitaxial_film", top_k_precursors=5)
        bb, bf = rb["best_route"], rf["best_route"]
        i1.append({
            "target": t,
            "bulk_powder": {"method": bb["method_family"], "precursors": bb["precursors"], "containment": bb["containment_kind"], "T_C": bb["T_C"]},
            "epitaxial_film": {"method": bf["method_family"], "precursors": bf["precursors"], "containment": bf["containment_kind"], "T_C": bf["T_C"], "plume": bf["physics_report"]["process_observables"]},
            "method_changed": bb["method_family"] != bf["method_family"],
            "precursor_changed": set(bb["precursors"]) != set(bf["precursors"]),
        })
    results["1_desired_product_form"] = i1

    # 2. Equipment availability (masking cleanly through allowed_methods)
    i2 = []
    for t in ("SrTiO3", "ZnO", "Al2O3"):
        eq = {}
        for name, form, allowed in [
            ("ceramic_only", "bulk_powder", {"bulk_solid_state"}),
            ("ald_only", "thin_film", {"atomic_layer_deposition"}),
            ("mbe_only", "thin_film", {"molecular_beam_epitaxy"}),
            ("pld_only", "thin_film", {"pulsed_laser_deposition"}),
        ]:
            r = planner.plan(t, desired_product_form=form, allowed_methods=allowed, top_k_precursors=5)["best_route"]
            eq[name] = {
                "method": r["method_family"],
                "precursors": r["precursors"],
                "balanced_ok": r["accepted"],
                "containment": r["containment_kind"],
                "dG_eff_kJ": r["physics_report"]["delta_G_eff_kJ_mol"],
            }
        i2.append({"target": t, "scenarios": eq})
    results["2_available_equipment"] = i2

    # 3. Max allowable temperature
    i3 = []
    for t in ("BaTiO3", "SrTiO3", "LiFePO4"):
        sw = []
        for max_t in (None, 800.0, 450.0, 250.0):
            r = planner.plan(t, desired_product_form="bulk_powder", max_temp_C=max_t, top_k_precursors=5)
            prop, best = r["raw_proposal_top1"], r["best_route"]
            sw.append({
                "max_temp_C": max_t,
                "T_C": best["T_C"],
                "neural_top1": prop["precursors"],
                "joint_accepted_top1": best["precursors"],
                "reranked": prop["precursors"] != best["precursors"],
                "dG_eff_kJ": best["physics_report"]["delta_G_eff_kJ_mol"],
            })
        i3.append({"target": t, "sweep": sw})
    results["3_max_allowable_temperature"] = i3

    # 4. Chamber pressure (decouple Neural vs Process-Specific Physics across PLD, Bulk, ALD)
    i4 = []
    pressures = [1e-5, 1.0, 100.0, 10000.0, 760000.0]
    for t, mf, tc, atm in [
        ("Al2O3", "atomic_layer_deposition", 250.0, "vacuum"),
        ("ZnO", "atomic_layer_deposition", 200.0, "vacuum"),
        ("BaTiO3", "bulk_solid_state", 1100.0, "air"),
        ("SrTiO3", "pulsed_laser_deposition", 750.0, "oxygen"),
    ]:
        base = cond_sel.predict_sets(t, method_family=mf, T_C=tc, pressure_mtorr=100.0, k=5)[0].precursors
        rows = []
        for pm in pressures:
            cands = cond_sel.predict_sets(t, method_family=mf, T_C=tc, pressure_mtorr=pm, k=5)
            rep_fixed = build_process_physical_representation(t, list(base), mf, tc, 60.0, pressure_mtorr=pm, atmosphere_kind=atm)
            plan_r = planner.plan(t, override_method_family=mf, pressure_mtorr=pm, atmosphere_kind=atm, max_temp_C=tc, top_k_precursors=5)
            rows.append({
                "pressure_mtorr": pm,
                "neural_only_top1": list(cands[0].precursors),
                "physics_fixed_balanced": rep_fixed.balanced_ok,
                "physics_fixed_dG": rep_fixed.delta_G_eff_kJ_mol,
                "physics_fixed_observables": rep_fixed.process_observables,
                "joint_best": plan_r["best_route"]["precursors"],
                "joint_dG": plan_r["best_route"]["physics_report"]["delta_G_eff_kJ_mol"],
            })
        i4.append({"target": t, "method": mf, "sweep": rows})
    results["4_chamber_pressure"] = i4

    # 5. Atmosphere (air, oxygen, inert, vacuum, reducing) with predominance redox & reducing pO2
    i5 = []
    for t, precs, tc, mf in [
        ("BaTiO3", ["BaCO3", "TiO2"], 1050.0, "bulk_solid_state"),
        ("MnFe2O4", ["Fe2O3", "MnCO3"], 1200.0, "bulk_solid_state"),
        ("CrTe3", ["Cr", "Te"], 850.0, "bulk_solid_state"),
    ]:
        rows = []
        for atm in ("air", "oxygen", "inert", "vacuum", "reducing"):
            rep = build_process_physical_representation(t, precs, mf, tc, 600.0, atmosphere_kind=atm)
            rows.append({
                "atmosphere": atm,
                "p_O2_bar": rep.redox["predominance"].get("p_O2_bar"),
                "redox_compatible": rep.redox["compatible"],
                "dG_eff_kJ": rep.delta_G_eff_kJ_mol,
                "containment": rep.containment_kind,
            })
        i5.append({"target": t, "precursors": precs, "sweep": rows})
    results["5_atmosphere"] = i5

    # 6. Permitted substrate (wired cleanly via evaluate_substrate_compatibility!)
    i6 = []
    for t, form in [("SrTiO3", "thin_film"), ("ZnO", "thin_film"), ("Al2O3", "thin_film")]:
        rows = []
        for sub in (None, "SrTiO3", "Si", "Glass", "PMMA"):
            r = planner.plan(t, desired_product_form=form, substrate_material=sub, top_k_precursors=5)["best_route"]
            rows.append({
                "substrate": sub or "none",
                "T_C": r["T_C"],
                "substrate_compatible": r["physics_report"]["substrate_compatibility"]["compatible"],
                "note": r["physics_report"]["substrate_compatibility"]["note"],
            })
        i6.append({"target": t, "sweep": rows})
    results["6_permitted_substrate"] = i6

    # 7. Precursor availability (via native excluded_precursors parameter!)
    i7 = []
    for t, form, excl in [
        ("SrTiO3", "bulk_powder", ["SrCO3"]),
        ("BaTiO3", "bulk_powder", ["BaCO3"]),
        ("Al2O3", "thin_film", ["AlMe3"]),
        ("ZnO", "thin_film", ["ZnO"]),
    ]:
        r_un = planner.plan(t, desired_product_form=form, top_k_precursors=8)["best_route"]
        r_ex = planner.plan(t, desired_product_form=form, excluded_precursors=excl, top_k_precursors=8)["best_route"]
        i7.append({
            "target": t,
            "excluded": excl,
            "unconstrained": {"precursors": r_un["precursors"], "accepted": r_un["accepted"], "dG": r_un["physics_report"]["delta_G_eff_kJ_mol"]},
            "with_exclusion": {"precursors": r_ex["precursors"], "accepted": r_ex["accepted"], "dG": r_ex["physics_report"]["delta_G_eff_kJ_mol"]},
        })
    results["7_precursor_availability"] = i7
    return results


def score_abcd(
    items: list[dict[str, Any]],
    gt_map: dict[tuple[str, str], list[set[str]]],
    proc_pred: ProcessProtocolPredictor,
    cond_sel: ProcessPrecursorSelector,
    agn_sel: ProcessPrecursorSelector,
    planner: ProcessFirstSynthesisPlanner,
) -> dict[str, Any]:
    buckets = defaultdict(lambda: defaultdict(list))
    for item_idx, it in enumerate(items):
        if item_idx > 0 and item_idx % 200 == 0:
            log.info("  score_abcd progress: %d/%d", item_idx, len(items))
        target, red, mf_true, form_ctx = it["target"], it["reduced"], it["method_family"], it.get("product_form", "unknown")
        gt_list = gt_map.get((mf_true, red), [it["gt_precs"]])

        # A: Agnostic baseline
        ca = agn_sel.predict_sets(target, "bulk_solid_state", None, None, k=5)
        t1a = set(ca[0].precursors) if ca else set()

        # B/C/D: Integrated Process-First
        plan_res = planner.plan(target, desired_product_form=form_ctx, top_k_precursors=5)
        raw_top1 = plan_res["raw_proposal_top1"]
        acc_route = plan_res["accepted_route"]
        best_route = plan_res["best_route"]

        # Unrecovered raw balance check for C vs D comparison
        t1b = set(raw_top1["raw_precursors"]) if raw_top1 else set()
        t1d_prop = set(best_route["precursors"]) if best_route else set()

        for sk in (it["slice"], "overall"):
            buckets[sk]["A_top1"].append(1.0 if any(t1a == g for g in gt_list) else 0.0)
            buckets[sk]["B_top1"].append(1.0 if any(t1b == g for g in gt_list) else 0.0)
            # C checks physics without reordering neural top-1
            c_bal = bool(raw_top1 and raw_top1["accepted"])
            buckets[sk]["C_prop_top1"].append(1.0 if any(t1b == g for g in gt_list) else 0.0)
            buckets[sk]["C_acc_cov"].append(1.0 if c_bal else 0.0)

            buckets[sk]["D_prop_top1"].append(1.0 if any(t1d_prop == g for g in gt_list) else 0.0)
            buckets[sk]["D_acc_cov"].append(1.0 if acc_route is not None else 0.0)
            if acc_route is not None:
                t1d_acc = set(acc_route["precursors"])
                buckets[sk]["D_acc_top1"].append(1.0 if any(t1d_acc == g for g in gt_list) else 0.0)
                buckets[sk]["D_acc_bal"].append(1.0 if acc_route["physics_report"]["balanced_ok"] else 0.0)

    out = {}
    for sk, d in buckets.items():
        out[sk] = {
            "n": len(d["A_top1"]),
            "Config_A": {"top1": round(float(np.mean(d["A_top1"])), 4)},
            "Config_B": {"top1": round(float(np.mean(d["B_top1"])), 4)},
            "Config_C": {"prop_top1": round(float(np.mean(d["C_prop_top1"])), 4), "accepted_cov": round(float(np.mean(d["C_acc_cov"])), 4)},
            "Config_D_integrated": {
                "prop_top1": round(float(np.mean(d["D_prop_top1"])), 4),
                "accepted_cov": round(float(np.mean(d["D_acc_cov"])), 4),
                "accepted_top1_on_accepted": round(float(np.mean(d["D_acc_top1"])), 4) if d["D_acc_top1"] else None,
                "accepted_balanced_rate": round(float(np.mean(d["D_acc_bal"])), 4) if d["D_acc_bal"] else None,
            },
        }
    return out


def rerun_9_component_protocol(planner: ProcessFirstSynthesisPlanner, proc_pred: ProcessProtocolPredictor) -> dict[str, Any]:
    eval_set = {x["qid"]: x for x in json.load(open(EVAL_SET_PATH, encoding="utf-8"))}
    manifest = {x["qid"]: x for x in json.load(open(MANIFEST_PATH, encoding="utf-8"))}
    raw_gt = json.load(open(RAW_GT_PATH, encoding="utf-8"))
    old_proto = json.load(open(OLD_PROTO_PATH, encoding="utf-8"))
    prev_sens = json.load(open(PREV_SENS_PATH, encoding="utf-8"))

    qids = sorted(eval_set.keys())
    prec_top1_prop, prec_top5_prop, prec_recalls = 0, 0, []
    accepted_n, accepted_bal, accepted_top1 = 0, 0, 0
    raw_bal = 0
    recovered_cases = []

    m_doc, m_ok = 0, 0
    mix_doc, mix_recall, mix_emitted = 0, 0, 0
    calc_doc, calc_recall, calc_bin, calc_emitted = 0, 0, 0, 0
    t_errs, d_errs, d_2_5x = [], [], 0
    atm_sound = 0
    cont_doc, cont_agree, cont_sound = 0, 0, 0
    cool_doc, cool_agree, cool_quench = 0, 0, 0

    for qid in qids:
        ev, man, rgt = eval_set[qid], manifest[qid], raw_gt[qid]
        target, gt_p = ev["target"], set(ev["truth_precursors"])

        plan = planner.plan(target, desired_product_form="bulk_powder", top_k_precursors=8)
        best = plan["best_route"]
        acc = plan["accepted_route"]
        raw_top1 = plan["raw_proposal_top1"]
        cands = plan["candidate_routes"]

        # Track conservation & deterministic non-oxide recovery (`ab019`)
        if raw_top1 and raw_top1["raw_precursors"] != raw_top1["precursors"]:
            recovered_cases.append({"qid": qid, "target": target, "raw_neural": raw_top1["raw_precursors"], "recovered": raw_top1["precursors"]})
        if acc:
            accepted_n += 1
            if acc["physics_report"]["balanced_ok"]:
                accepted_bal += 1
            if set(acc["precursors"]) == gt_p:
                accepted_top1 += 1
        if best and best["physics_report"]["balanced_ok"]:
            raw_bal += 1

        psets = [set(c["precursors"]) for c in cands]
        if psets and psets[0] == gt_p:
            prec_top1_prop += 1
        if any(ps == gt_p for ps in psets):
            prec_top5_prop += 1
        prec_recalls.append(len(psets[0] & gt_p) / max(len(gt_p), 1) if psets else 0.0)

        gt_m = man.get("synthesis_method", "unknown")
        if gt_m != "unknown":
            m_doc += 1
            if gt_m == best["method_family"]:
                m_ok += 1

        has_gt_mix = any(any(k in op.lower() for k in ("mix", "mill", "grind", "ground", "reground", "homogen", "agate", "ball", "pulveriz")) for op in rgt["mixing_ops"])
        pred_mix = "mechanical_mixing" in best["steps"]
        if pred_mix:
            mix_emitted += 1
        if has_gt_mix:
            mix_doc += 1
            if pred_mix:
                mix_recall += 1

        has_gt_calc = any("calcin" in op.lower() for op in rgt["calc_ops"]) or any(s.get("stage_type") == "calcination" for s in man.get("thermal_stages", []))
        pred_calc = "preliminary_calcination" in best["steps"]
        if pred_calc:
            calc_emitted += 1
        if has_gt_calc:
            calc_doc += 1
            if pred_calc:
                calc_recall += 1
        if has_gt_calc == pred_calc:
            calc_bin += 1

        if ev.get("truth_T_C") is not None:
            t_errs.append(abs(best["T_C"] - ev["truth_T_C"]))
        if ev.get("truth_time_h") and ev["truth_time_h"] > 0:
            dh = best["duration_min"] / 60.0
            d_errs.append(abs(dh - ev["truth_time_h"]))
            if max(dh, ev["truth_time_h"]) / min(dh, ev["truth_time_h"]) <= 2.5:
                d_2_5x += 1

        has_o = "O" in try_parse(target)[0].elements
        if (has_o and best["atmosphere_kind"] in ("air", "oxygen", "inert", "vacuum")) or (not has_o and best["atmosphere_kind"] in ("inert", "vacuum", "reducing")):
            atm_sound += 1

        # Containment (8 documented)
        cont_hits = []
        for a in rgt["all_actions"]:
            subj = (a.get("subject") or "").lower()
            if any(w in subj for w in ("quartz", "ampoule", "sealed tube", "tubes", "vacuum - sealed")):
                cont_hits.append("sealed_ampoule")
            elif any(w in subj for w in ("crucible", "pellets", "compacts", "alumina")):
                cont_hits.append("open_flow")
        if cont_hits:
            cont_doc += 1
            gt_c = "sealed_ampoule" if "sealed_ampoule" in cont_hits else "open_flow"
            if gt_c == best["containment_kind"]:
                cont_agree += 1
        if best["physics_report"]["volatility"].get("is_compatible", True):
            cont_sound += 1

        # Cooling (16 documented)
        synth_cools = [
            (a.get("act_token") or "").lower()
            for a in rgt["all_actions"]
            if (a.get("act_type") == "Cooling" or any(k in (a.get("act_token") or "").lower() for k in ("cool", "quench")))
            and not any(bad in (a.get("subject") or "").lower() for bad in ("magnetization", "zero - field", "zero-field", "field", "spin", "measurement", "scattering"))
        ]
        if synth_cools:
            cool_doc += 1
            if any("quench" in c for c in synth_cools):
                cool_quench += 1
            elif any("controlled_cooling" in st for st in best["steps"]):
                cool_agree += 1

    return {
        "earlier_planner": old_proto["summary"],
        "previous_naive_process_first": prev_sens["protocol_level_comparison"]["new_process_first_summary"],
        "integrated_process_representations": {
            "conservation_gate": {
                "accepted_recommendations": f"{accepted_n}/30 ({accepted_n/30*100:.1f}%)",
                "accepted_balanced_rate": f"{accepted_bal}/{accepted_n} ({accepted_bal/max(accepted_n,1)*100:.1f}%)",
                "deterministic_nonoxide_recoveries": recovered_cases,
            },
            "1_precursor_set": {
                "proposal_top1": f"{prec_top1_prop}/30 ({prec_top1_prop/30*100:.1f}%)",
                "proposal_top5": f"{prec_top5_prop}/30 ({prec_top5_prop/30*100:.1f}%)",
                "accepted_top1": f"{accepted_top1}/{accepted_n} ({accepted_top1/max(accepted_n,1)*100:.1f}%)",
                "mean_recall": round(float(np.mean(prec_recalls)), 4),
            },
            "2_synthesis_method": {"matches": f"{m_ok}/{m_doc} ({m_ok/max(m_doc,1)*100:.1f}%)"},
            "3_mixing_and_grinding": {"emitted": mix_emitted, "recall_on_gt": f"{mix_recall}/{mix_doc} ({mix_recall/max(mix_doc,1)*100:.1f}%)"},
            "4_preliminary_calcination": {
                "emitted": calc_emitted,
                "recall_on_gt_explicit": f"{calc_recall}/{calc_doc} ({calc_recall/max(calc_doc,1)*100:.1f}%)",
                "binary_agreement_30": f"{calc_bin}/30 ({calc_bin/30*100:.1f}%)",
            },
            "5_reaction_temperature": {"mae_C": round(float(np.mean(t_errs)), 1), "median_ae_C": round(float(np.median(t_errs)), 1)},
            "6_reaction_duration": {"mae_h": round(float(np.mean(d_errs)), 1), "median_ae_h": round(float(np.median(d_errs)), 1), "within_2_5x": f"{d_2_5x}/{len(d_errs)} ({d_2_5x/max(len(d_errs),1)*100:.1f}%)"},
            "7_atmosphere": {"physical_soundness": f"{atm_sound}/30 ({atm_sound/30*100:.1f}%)"},
            "8_containment": {"matches_on_explicit": f"{cont_agree}/{cont_doc} ({cont_agree/max(cont_doc,1)*100:.1f}%)", "volatility_soundness": f"{cont_sound}/30 ({cont_sound/30*100:.1f}%)"},
            "9_cooling_procedure": {"matches_on_explicit": f"{cool_agree}/{cool_doc} ({cool_agree/max(cool_doc,1)*100:.1f}%)", "gt_quench_count": cool_quench},
        },
    }


def main():
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_DIR / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_DIR / "process_precursor_selector.pt")
    agn_sel = ProcessPrecursorSelector.load(CKPT_DIR / "agnostic_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    log.info("=== 1. Integrated Controlled 7-Intervention Sensitivity ===")
    interventions = run_interventions(planner, proc_pred, cond_sel)

    log.info("=== 2. Integrated 4-Config Attribution (A/B/C/D) ===")
    ev = json.load(open(EVAL_SET_PATH, encoding="utf-8"))
    frozen_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    frozen_reduced = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}
    records, _, _, test_idx = build_unified_training_records(frozen_dois, frozen_reduced)
    tf_idx = [int(i) for i in test_idx if records[int(i)]["method_family"] != "bulk_solid_state" and records[int(i)]["precursor_names"]]
    bulk_idx = [int(i) for i in test_idx if records[int(i)]["method_family"] == "bulk_solid_state" and records[int(i)]["precursor_names"]][:800]

    mp_items = []
    mp_gt_map: dict[tuple[str, str], list[set[str]]] = defaultdict(list)
    for i in tf_idx + bulk_idx:
        r = records[i]
        norm_p = {cp for raw_p in r["precursor_names"] if (cp := canonicalize_process_precursor(str(raw_p))) and parse_process_precursor_elements(cp) is not None}
        if not norm_p:
            continue
        mp_gt_map[(r["method_family"], r["reduced_target"])].append(norm_p)
        mp_items.append({"target": r["target_material"], "reduced": r["reduced_target"], "method_family": r["method_family"], "product_form": r["product_form"], "gt_precs": norm_p, "slice": "thin_film" if r["method_family"] != "bulk_solid_state" else "bulk_solid_state"})

    abcd_mp = score_abcd(mp_items, mp_gt_map, proc_pred, cond_sel, agn_sel, planner)

    n30_items = [{"target": x["target"], "reduced": x["reduced_target"], "method_family": "bulk_solid_state", "product_form": "bulk_powder", "gt_precs": set(x["truth_precursors"]), "slice": "frozen_n30"} for x in ev]
    n30_gt_map = {("bulk_solid_state", it["reduced"]): [it["gt_precs"]] for it in n30_items}
    abcd_n30 = score_abcd(n30_items, n30_gt_map, proc_pred, cond_sel, agn_sel, planner)

    log.info("=== 3. Integrated 9-Component Protocol Re-Run ===")
    proto = rerun_9_component_protocol(planner, proc_pred)

    report = {
        "execution_time_s": round(time.time() - t0, 2),
        "controlled_interventions": interventions,
        "abcd_multiprocess": abcd_mp,
        "abcd_frozen_n30": abcd_n30,
        "protocol_comparison": proto,
    }
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info("Integrated evaluation saved to %s", OUT_JSON_PATH)


if __name__ == "__main__":
    main()
