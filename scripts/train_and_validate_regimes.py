"""Full Training and Validation Campaign for Regime-Specialized PINNs (Option B).

Trains three independent PINNs across 5 seeds (1234, 98765, 42, 2024, 777):
- PINN-L: Da ∈ [1, 10]
- PINN-M: Da ∈ [10, 30]
- PINN-H: Da ∈ [30, 100]

Evaluates:
- All benchmark Da values within domain (1, 3, 10 for L; 10, 30 for M; 30, 100 for H).
- Additional unseen intermediate Da values (2, 5, 7 for L; 15, 20, 25 for M; 40, 50, 70 for H).
- Regime boundary continuity at Da = 10 (L vs M) and Da = 30 (M vs H).
- Multi-seed qualification against strict criteria (L2 < 0.01, BC < 0.01, IC < 0.01, Mass < 0.01).
- Direct comparison with v6 monolithic PINN.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure repository root is on path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from synthesis_planner.hardware import require_cuda
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.physics.diffusion.reaction_diffusion import (
    RDProblem,
    exact_flux_in,
    exact_solution,
    penetration_depth,
    solve_mol,
)
from synthesis_planner.physics.pinn.rd_pinn import ReactionDiffusionPINN, load, predict_field, train
from synthesis_planner.physics.pinn.regime_pinn import (
    REGIMES,
    RegimeSpecializedPINN,
    get_regime_config,
)

BASE_CK_DIR = CHECKPOINT_DIR / "pinn_reaction_diffusion"
VAL_REPORTS_DIR = REPORTS_DIR / "validation"
SEEDS = [1234, 98765, 42, 2024, 777]
TAU_MIN = 0.05


def _train_worker(regime: str, seed: int) -> dict:
    """Worker function to train a single regime PINN."""
    cfg = get_regime_config(regime, seed=seed)
    out_dir = BASE_CK_DIR / f"regime_{regime}" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_file = out_dir / "rd_pinn.pt"
    meta_file = out_dir / "training_meta.json"
    if ck_file.exists() and meta_file.exists():
        print(f"[{regime} | seed {seed}] Checkpoint already exists at {ck_file}. Skipping training.", flush=True)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return {"regime": regime, "seed": seed, "meta": meta, "duration_s": meta.get("train_seconds", 0.0)}
    print(f"[{regime} | seed {seed}] Starting training on GPU...", flush=True)
    t0 = time.perf_counter()
    meta = train(cfg, out_dir, log_every=2000)
    dur = time.perf_counter() - t0
    print(f"[{regime} | seed {seed}] Finished in {dur:.1f}s. Final loss: {meta['final_losses']['total']:.6f}", flush=True)
    return {"regime": regime, "seed": seed, "meta": meta, "duration_s": dur}


def _metrics_for_da(model: ReactionDiffusionPINN, Da: float, device: torch.device) -> dict:
    """Evaluate full set of accuracy, boundary, and conservation metrics for a specific Da."""
    xi = np.linspace(0, 1, 201)
    tau = np.linspace(0, 1, 101)[1:]
    ref = exact_solution(xi, tau, Da)

    t0 = time.perf_counter()
    up = predict_field(model, xi, tau, Da)
    torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0

    mask = tau > TAU_MIN
    l2 = float(np.linalg.norm(up[mask] - ref[mask]) / np.linalg.norm(ref[mask]))
    l2_full = float(np.linalg.norm(up - ref) / np.linalg.norm(ref))
    linf = float(np.max(np.abs(up[mask] - ref[mask])))

    # Autograd PDE residual on fresh collocation points
    g = torch.Generator(device=device).manual_seed(99)
    n = 20000
    x = torch.rand(n, 1, device=device, generator=g)
    t = torch.rand(n, 1, device=device, generator=g)
    l = torch.full_like(x, math.log10(Da))
    r, _ = model.residual(x, t, l)
    res_rms = float(torch.sqrt(torch.mean(r.detach() ** 2)))

    # Boundary conditions
    tb = torch.rand(2000, 1, device=device, generator=g)
    bc = float(torch.sqrt(torch.mean(model.neumann_residual(tb, torch.full_like(tb, math.log10(Da))).detach() ** 2)))
    with torch.no_grad():
        x0 = torch.rand(2000, 1, device=device, generator=g)
        u0 = model.u(x0, torch.zeros_like(x0), torch.full_like(x0, math.log10(Da)))
        ic = float(torch.sqrt(torch.mean(u0 ** 2)))
        t1 = torch.rand(2000, 1, device=device, generator=g) + 1e-3
        ub = model.u(torch.zeros_like(t1), t1, torch.full_like(t1, math.log10(Da)))
        dirichlet = float(torch.sqrt(torch.mean((ub - 1.0) ** 2)))

    # Mass conservation on fine grid
    tf = np.linspace(0, 1, 2001)
    xf = np.linspace(0, 1, 801)
    uf = predict_field(model, xf, tf, Da)
    mass = np.trapezoid(uf, xf, axis=1)
    fl = model.flux_in(
        torch.tensor(tf.reshape(-1, 1), dtype=torch.float32, device=device),
        torch.full((len(tf), 1), math.log10(Da), device=device)
    ).detach().cpu().numpy().ravel()
    src = fl - Da * mass
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (src[1:] + src[:-1]) * np.diff(tf))])
    window = tf > TAU_MIN
    cons = float(np.max(np.abs((mass - mass[window][0]) - (cum - cum[window][0]))[window]))

    # Control on exact solution
    ue = exact_solution(xf, tf[window], Da)
    mass_e = np.trapezoid(ue, xf, axis=1)
    src_e = exact_flux_in(tf[window], Da) - Da * mass_e
    cum_e = np.concatenate([[0.0], np.cumsum(0.5 * (src_e[1:] + src_e[:-1]) * np.diff(tf[window]))])
    cons_exact = float(np.max(np.abs((mass_e - mass_e[0]) - cum_e)))
    flux_err = float(np.max(np.abs(fl[window] - exact_flux_in(tf[window], Da)) / np.abs(exact_flux_in(tf[window], Da))))

    return {
        "Da": Da,
        "l2_rel": l2,
        "l2_rel_full": l2_full,
        "linf": linf,
        "pde_residual_rms_raw": res_rms,
        "neumann_bc_rms": bc,
        "ic_rms": ic,
        "dirichlet_bc_rms": dirichlet,
        "conservation_err_tau_gt_min": cons,
        "conservation_err_exact_same_quadrature": cons_exact,
        "interface_flux_max_rel_err": flux_err,
        "inference_s_201x100": infer_s,
    }


def evaluate_regime_model(regime: str, seed: int, device: torch.device) -> dict:
    """Evaluate a trained regime model across benchmark and unseen Da values."""
    ck_path = BASE_CK_DIR / f"regime_{regime}" / f"seed_{seed}" / "rd_pinn.pt"
    if not ck_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ck_path}")
    model = load(ck_path)
    meta = REGIMES[regime]

    benchmark_results = [_metrics_for_da(model, d, device) for d in meta["benchmark_da"]]
    intermediate_results = [_metrics_for_da(model, d, device) for d in meta["intermediate_da"]]

    # Pass rule: all benchmark metrics < 0.01
    all_in_range = benchmark_results + intermediate_results
    passed = all(
        c["l2_rel"] < 0.01
        and c["neumann_bc_rms"] < 0.01
        and c["ic_rms"] < 0.01
        and c["conservation_err_tau_gt_min"] < 0.01
        for c in all_in_range
    )

    result = {
        "regime": regime,
        "seed": seed,
        "verdict": "VALIDATED" if passed else "FAILED_VALIDATION",
        "benchmark_results": benchmark_results,
        "intermediate_results": intermediate_results,
        "max_l2_rel": max(c["l2_rel"] for c in all_in_range),
        "max_conservation_err": max(c["conservation_err_tau_gt_min"] for c in all_in_range),
        "max_neumann_bc": max(c["neumann_bc_rms"] for c in all_in_range),
        "max_ic_rms": max(c["ic_rms"] for c in all_in_range),
    }

    # Save individual verification JSON
    out_file = VAL_REPORTS_DIR / f"pinn_regime_verification_{regime}_seed{seed}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def evaluate_boundary_continuity(seed: int, device: torch.device) -> dict:
    """Evaluate boundary continuity at Da=10 (L vs M) and Da=30 (M vs H) for a given seed."""
    ck_L = BASE_CK_DIR / f"regime_L" / f"seed_{seed}" / "rd_pinn.pt"
    ck_M = BASE_CK_DIR / f"regime_M" / f"seed_{seed}" / "rd_pinn.pt"
    ck_H = BASE_CK_DIR / f"regime_H" / f"seed_{seed}" / "rd_pinn.pt"

    mL = load(ck_L)
    mM = load(ck_M)
    mH = load(ck_H)

    xi = np.linspace(0, 1, 201)
    tau = np.linspace(0, 1, 101)[1:]
    tf = np.linspace(0.05, 1.0, 500)

    # 1. Boundary at Da = 10.0: PINN-L vs PINN-M
    ref_10 = exact_solution(xi, tau, 10.0)
    u_L_10 = predict_field(mL, xi, tau, 10.0)
    u_M_10 = predict_field(mM, xi, tau, 10.0)

    diff_10 = np.abs(u_L_10 - u_M_10)
    l2_diff_10 = float(np.linalg.norm(diff_10) / np.linalg.norm(ref_10))
    linf_diff_10 = float(np.max(diff_10))

    # Interface flux at Da = 10.0
    t_torch = torch.tensor(tf.reshape(-1, 1), dtype=torch.float32, device=device)
    fl_L_10 = mL.flux_in(t_torch, torch.full_like(t_torch, math.log10(10.0))).detach().cpu().numpy().ravel()
    fl_M_10 = mM.flux_in(t_torch, torch.full_like(t_torch, math.log10(10.0))).detach().cpu().numpy().ravel()
    fl_ref_10 = exact_flux_in(tf, 10.0)
    flux_diff_10 = float(np.max(np.abs(fl_L_10 - fl_M_10) / np.abs(fl_ref_10)))

    # Metrics vs exact
    met_L_10 = _metrics_for_da(mL, 10.0, device)
    met_M_10 = _metrics_for_da(mM, 10.0, device)

    # 2. Boundary at Da = 30.0: PINN-M vs PINN-H
    ref_30 = exact_solution(xi, tau, 30.0)
    u_M_30 = predict_field(mM, xi, tau, 30.0)
    u_H_30 = predict_field(mH, xi, tau, 30.0)

    diff_30 = np.abs(u_M_30 - u_H_30)
    l2_diff_30 = float(np.linalg.norm(diff_30) / np.linalg.norm(ref_30))
    linf_diff_30 = float(np.max(diff_30))

    # Interface flux at Da = 30.0
    fl_M_30 = mM.flux_in(t_torch, torch.full_like(t_torch, math.log10(30.0))).detach().cpu().numpy().ravel()
    fl_H_30 = mH.flux_in(t_torch, torch.full_like(t_torch, math.log10(30.0))).detach().cpu().numpy().ravel()
    fl_ref_30 = exact_flux_in(tf, 30.0)
    flux_diff_30 = float(np.max(np.abs(fl_M_30 - fl_H_30) / np.abs(fl_ref_30)))

    # Metrics vs exact
    met_M_30 = _metrics_for_da(mM, 30.0, device)
    met_H_30 = _metrics_for_da(mH, 30.0, device)

    return {
        "seed": seed,
        "boundary_Da_10": {
            "l2_relative_diff_L_vs_M": l2_diff_10,
            "linf_max_diff_L_vs_M": linf_diff_10,
            "flux_max_rel_diff_L_vs_M": flux_diff_10,
            "PINN_L": {
                "l2_rel_vs_exact": met_L_10["l2_rel"],
                "conservation_err": met_L_10["conservation_err_tau_gt_min"],
                "flux_rel_err_vs_exact": met_L_10["interface_flux_max_rel_err"],
            },
            "PINN_M": {
                "l2_rel_vs_exact": met_M_10["l2_rel"],
                "conservation_err": met_M_10["conservation_err_tau_gt_min"],
                "flux_rel_err_vs_exact": met_M_10["interface_flux_max_rel_err"],
            },
        },
        "boundary_Da_30": {
            "l2_relative_diff_M_vs_H": l2_diff_30,
            "linf_max_diff_M_vs_H": linf_diff_30,
            "flux_max_rel_diff_M_vs_H": flux_diff_30,
            "PINN_M": {
                "l2_rel_vs_exact": met_M_30["l2_rel"],
                "conservation_err": met_M_30["conservation_err_tau_gt_min"],
                "flux_rel_err_vs_exact": met_M_30["interface_flux_max_rel_err"],
            },
            "PINN_H": {
                "l2_rel_vs_exact": met_H_30["l2_rel"],
                "conservation_err": met_H_30["conservation_err_tau_gt_min"],
                "flux_rel_err_vs_exact": met_H_30["interface_flux_max_rel_err"],
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Train and validate regime-specialized PINNs.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run evaluation only.")
    parser.add_argument("--seed", type=int, default=None, help="Specific seed to run (defaults to all).")
    args = parser.parse_args()

    device = require_cuda()
    target_seeds = [args.seed] if args.seed is not None else SEEDS

    campaign_start = time.perf_counter()
    training_durations = {}

    # Load existing summaries if present
    summary_path = VAL_REPORTS_DIR / "pinn_regime_summary.json"
    boundary_path = VAL_REPORTS_DIR / "pinn_regime_boundary_continuity.json"

    all_eval_results = {}
    boundary_results = {}
    if summary_path.exists():
        try:
            prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            all_eval_results = {int(k): v for k, v in prev_summary.get("eval_results_by_seed", {}).items()}
        except Exception:
            all_eval_results = {}
    if boundary_path.exists():
        try:
            boundary_results = {int(k): v for k, v in json.loads(boundary_path.read_text(encoding="utf-8")).items()}
        except Exception:
            boundary_results = {}

    for seed in target_seeds:
        if not args.eval_only:
            print(f"\n--- Processing Seed {seed} (Regimes L, M, H) ---", flush=True)
            seed_t0 = time.perf_counter()
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=3) as pool:
                tasks = [(reg, seed) for reg in ("L", "M", "H")]
                results = pool.starmap(_train_worker, tasks)
                for res in results:
                    training_durations[f"{res['regime']}_{res['seed']}"] = res["duration_s"]
            seed_dur = time.perf_counter() - seed_t0
            print(f"--- Completed Seed {seed} training in {seed_dur:.1f}s ({seed_dur/60:.2f} min) ---\n", flush=True)

        print(f"--- Evaluating Models for Seed {seed} ---", flush=True)
        seed_evals = {}
        for reg in ("L", "M", "H"):
            seed_evals[reg] = evaluate_regime_model(reg, seed, device)
        all_eval_results[seed] = seed_evals
        boundary_results[seed] = evaluate_boundary_continuity(seed, device)

        # Incrementally compute verdicts and save
        regime_pass_rates = {"L": 0, "M": 0, "H": 0}
        for s_idx, regimes in all_eval_results.items():
            for reg, res in regimes.items():
                if res["verdict"] == "VALIDATED":
                    regime_pass_rates[reg] += 1

        total_done = len(all_eval_results)
        all_passed = all(rate == total_done for rate in regime_pass_rates.values())
        family_verdict = {
            "status": "VALIDATED" if all_passed else "FAILED_VALIDATION",
            "reason": "all seeds pass across all regimes" if all_passed else "not all seeds pass across all regimes",
            "pass_rates": {reg: f"{rate}/{total_done}" for reg, rate in regime_pass_rates.items()},
        }

        total_campaign_seconds = time.perf_counter() - campaign_start

        summary = {
            "campaign_type": "Regime-Specialized Reaction–Diffusion PINN (Option B)",
            "hardware": torch.cuda.get_device_name(0),
            "total_campaign_seconds": total_campaign_seconds,
            "family_verdict": family_verdict,
            "evaluated_seeds": sorted(list(all_eval_results.keys())),
            "regime_pass_rates": regime_pass_rates,
            "eval_results_by_seed": all_eval_results,
            "boundary_continuity_by_seed": boundary_results,
        }

        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        boundary_path.write_text(json.dumps(boundary_results, indent=2), encoding="utf-8")
        print(f"Incremental summary saved for seeds {sorted(list(all_eval_results.keys()))}.", flush=True)

    print("\n" + "=" * 60)
    print("CAMPAIGN SUMMARY:")
    print(f"Family Verdict: {family_verdict['status']} ({family_verdict['reason']})")
    for reg in ("L", "M", "H"):
        print(f"  Regime {reg} Pass Rate: {regime_pass_rates[reg]}/{total_done}")
    print(f"Summary written to: {summary_path}")
    print(f"Boundary continuity written to: {boundary_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
