"""End-to-End Verification of PVD Conservation Triage, Operating-Domain Enforcement,
and Asymmetric Residual Uncertainty on Real Frozen Checkpoints.

Outputs: reports/validation/domain_and_pvd_fix_verification.json
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter

import numpy as np

from scripts.train_and_eval_process_first import build_unified_training_records
from synthesis_planner.agents.planner.process_first_planner import ProcessFirstSynthesisPlanner
from synthesis_planner.chem.formula import try_parse
from synthesis_planner.models.process.process_precursor_selector import (
    ProcessPrecursorSelector,
    canonicalize_process_precursor,
)
from synthesis_planner.models.process.process_predictor import ProcessProtocolPredictor
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.physics.thermodynamics.solution_thermo import (
    evaluate_process_physics,
    get_hull_residual_distribution,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("verify_fixes")

CKPT_DIR = CHECKPOINT_DIR / "process_first"
OUT_PATH = REPORTS_DIR / "validation" / "domain_and_pvd_fix_verification.json"


def main():
    t0 = time.time()
    proc_pred = ProcessProtocolPredictor.load(CKPT_DIR / "process_predictor.pt")
    cond_sel = ProcessPrecursorSelector.load(CKPT_DIR / "process_precursor_selector.pt")
    planner = ProcessFirstSynthesisPlanner(proc_pred, cond_sel)

    ev = json.load(open(REPORTS_DIR / "benchmark" / "ablation_frozen_eval_set_n30.json", encoding="utf-8"))
    frozen_dois = {str(x.get("doi") or "").strip().lower() for x in ev if x.get("doi")}
    frozen_reduced = {p.reduced for x in ev if (p := try_parse(x["target"])[0]) is not None}

    records, _, _, test_idx = build_unified_training_records(frozen_dois, frozen_reduced)
    tf_test = [records[int(i)] for i in test_idx if records[int(i)]["method_family"] != "bulk_solid_state"]

    # 1. Held-out thin-film PVD conservation & status breakdown (n = 175)
    tf_status_counts: Counter[str] = Counter()
    tf_cons_counts: Counter[str] = Counter()
    tf_by_method: dict[str, Counter[str]] = {}
    sample_conditional = []
    sample_blocked = []

    for r in tf_test:
        res = planner.plan(
            r["target_material"],
            desired_product_form=r.get("product_form") or "thin_film",
            atmosphere_kind=r.get("atmosphere_kind"),
            pressure_mtorr=r.get("growth_pressure_mtorr"),
            top_k_precursors=5,
        )
        mf = res["operating_domain"].get("method_family", r["method_family"])
        best = res["best_route"]
        cons_st = best["conservation_status"] if best else "none"
        tf_status_counts[res["status"]] += 1
        tf_cons_counts[cons_st] += 1
        tf_by_method.setdefault(mf, Counter())[cons_st] += 1

        if res["status"] == "CONDITIONAL_RECOMMENDATION" and len(sample_conditional) < 5:
            sample_conditional.append({
                "target": r["target_material"],
                "method": mf,
                "precursors": best["precursors"] if best else None,
                "conservation_status": cons_st,
                "balanced_ok": best["physics_report"]["balanced_ok"] if best else None,
                "note": (best["physics_report"].get("process_observables", {}).get("pvd_conservation") or {}).get("note"),
            })
        if res["status"] in ("GUARD_BLOCKED_UNBALANCED", "GROWTH_INFEASIBLE") and len(sample_blocked) < 5:
            sample_blocked.append({
                "target": r["target_material"],
                "method": mf,
                "precursors": best["precursors"] if best else None,
                "conservation_status": cons_st,
                "rejection_reasons": best["rejection_reasons"] if best else [],
            })

    # 2. Enforced operating-domain inference probes on real frozen checkpoints
    ood_probes = {}
    for req in ("sol_gel", "hydrothermal", "molten_flux_growth", "chemical_vapor_transport", "melt_quenching"):
        p = planner.plan("BaTiO3", override_method_family=req)
        ood_probes[req] = {"status": p["status"], "abstained": p.get("abstained"), "best_route": p["best_route"]}

    ald_al2o3 = planner.plan("Al2O3", override_method_family="atomic_layer_deposition")
    ald_zno = planner.plan("ZnO", override_method_family="atomic_layer_deposition", available_precursors=["ZnEt2", "H2O", "O2 plasma"])
    mbe_sto = planner.plan("SrTiO3", override_method_family="molecular_beam_epitaxy")
    pmma_sto = planner.plan("SrTiO3", override_method_family="pulsed_laser_deposition", substrate_material="PMMA")

    # 3. Frozen N=30 bulk check (confirm zero regression & asymmetric thermo intervals on mixed oxides)
    n30_accepted = 0
    n30_top1 = 0
    n30_asym_samples = []
    for row in ev:
        res = planner.plan(row["target"], desired_product_form="bulk_powder", top_k_precursors=8)
        acc = res["accepted_route"]
        gt = {canonicalize_process_precursor(p) or p for p in row["truth_precursors"]}
        if acc is not None:
            n30_accepted += 1
            if {canonicalize_process_precursor(p) or p for p in acc["precursors"]} == gt:
                n30_top1 += 1
            unc = acc["physics_report"].get("thermo_uncertainty")
            if unc and unc.get("uncertainty_mode") == "asymmetric_empirical_loo_residual_distribution" and len(n30_asym_samples) < 4:
                n30_asym_samples.append({
                    "target": row["target"],
                    "precursors": acc["precursors"],
                    "dG_kJ_mol": acc["physics_report"]["delta_G_eff_kJ_mol"],
                    "interval_80_kJ_mol": unc["delta_G_interval_80_kJ_mol"],
                    "interval_90_kJ_mol": unc["delta_G_interval_90_kJ_mol"],
                })

    dist = get_hull_residual_distribution()
    payload = {
        "execution_time_s": round(time.time() - t0, 2),
        "thin_film_pvd_conservation_n": len(tf_test),
        "thin_film_plan_statuses": dict(tf_status_counts),
        "thin_film_conservation_statuses": dict(tf_cons_counts),
        "thin_film_by_method": {k: dict(v) for k, v in tf_by_method.items()},
        "sample_conditional_pvd": sample_conditional,
        "sample_blocked_pvd": sample_blocked,
        "ood_abstention_probes": ood_probes,
        "ald_temperature_enforcement": {
            "Al2O3_no_curated_match": {
                "status": ald_al2o3["status"],
                "recommended_T_C": ald_al2o3["best_route"]["T_C"],
                "temp_rec": ald_al2o3["best_route"]["physics_report"]["temperature_recommendation"],
            },
            "ZnO_ZnEt2_curated_override": {
                "status": ald_zno["status"],
                "recommended_T_C": ald_zno["best_route"]["T_C"],
                "temp_rec": ald_zno["best_route"]["physics_report"]["temperature_recommendation"],
            },
        },
        "mbe_exploratory_enforcement": {
            "status": mbe_sto["status"],
            "recommended_T_C": mbe_sto["best_route"]["T_C"],
            "temp_rec": mbe_sto["best_route"]["physics_report"]["temperature_recommendation"],
        },
        "pmma_clamped_feasibility_enforcement": {
            "status": pmma_sto["status"],
            "accepted": pmma_sto["best_route"]["accepted"],
            "growth_feasible": pmma_sto["best_route"]["growth_feasible"],
            "T_C": pmma_sto["best_route"]["T_C"],
            "feasibility": pmma_sto["best_route"]["physics_report"]["growth_feasibility"],
        },
        "n30_bulk_verification": {
            "accepted": f"{n30_accepted}/{len(ev)}",
            "accepted_top1": f"{n30_top1}/{len(ev)}",
            "asymmetric_hull_interval_examples": n30_asym_samples,
        },
        "hull_residual_distribution": dist.to_summary_dict(),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Saved verification report to %s in %.2fs", OUT_PATH, time.time() - t0)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
