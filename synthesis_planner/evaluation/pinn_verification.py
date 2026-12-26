"""Train and verify the parametric reaction–diffusion PINN against independent references.

Reports (``reports/validation/pinn_verification.json``):
* relative L2 solution error vs the exact solution (τ > 0.05 and full window), in- and
  out-of-training-range Da;
* raw PDE residual RMS on fresh collocation points;
* Neumann BC error RMS (Dirichlet is exact by construction) and IC error RMS;
* global conservation error (mass vs integrated interface flux − consumption);
* parametric UQ: Da log-normal uncertainty propagated through the PINN vs through the MOL solver;
* training and inference cost vs the conventional solvers;
* checkpoint save → reload reproducibility.
The PINN is *not* declared validated by loss decrease; the decision rule is in ``_verdict``.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from synthesis_planner.hardware import require_cuda
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.physics.diffusion.reaction_diffusion import (
    RDProblem, exact_flux_in, exact_solution, penetration_depth, solve_fipy, solve_mol)
from synthesis_planner.physics.pinn.rd_pinn import PINNConfig, load, predict_field, train

log = logging.getLogger(__name__)
CK_DIR = CHECKPOINT_DIR / "pinn_reaction_diffusion"
TAU_MIN = 0.05


def _metrics_for_da(model, Da: float, device) -> dict:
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

    g = torch.Generator(device=device).manual_seed(99)
    n = 20000
    x = torch.rand(n, 1, device=device, generator=g)
    t = torch.rand(n, 1, device=device, generator=g)
    l = torch.full_like(x, math.log10(Da))
    r, _ = model.residual(x, t, l)
    res_rms = float(torch.sqrt(torch.mean(r.detach() ** 2)))
    tb = torch.rand(2000, 1, device=device, generator=g)
    bc = float(torch.sqrt(torch.mean(model.neumann_residual(tb, torch.full_like(tb, math.log10(Da))).detach() ** 2)))
    with torch.no_grad():  # IC and Dirichlet BC are imposed by the ansatz; measured anyway
        x0 = torch.rand(2000, 1, device=device, generator=g)
        u0 = model.u(x0, torch.zeros_like(x0), torch.full_like(x0, math.log10(Da)))
        ic = float(torch.sqrt(torch.mean(u0 ** 2)))
        t1 = torch.rand(2000, 1, device=device, generator=g) + 1e-3
        ub = model.u(torch.zeros_like(t1), t1, torch.full_like(t1, math.log10(Da)))
        dirichlet = float(torch.sqrt(torch.mean((ub - 1) ** 2)))

    # conservation: ∫u(τ) dξ vs ∫₀^τ (flux_in − Da ∫u) dτ' on a fine time grid
    tf = np.linspace(0, 1, 2001)
    xf = np.linspace(0, 1, 801)
    uf = predict_field(model, xf, tf, Da)
    mass = np.trapezoid(uf, xf, axis=1)
    fl = model.flux_in(torch.tensor(tf.reshape(-1, 1), dtype=torch.float32, device=device),
                       torch.full((len(tf), 1), math.log10(Da), device=device)).detach().cpu().numpy().ravel()
    src = fl - Da * mass
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (src[1:] + src[:-1]) * np.diff(tf))])
    window = tf > TAU_MIN
    cons = float(np.max(np.abs((mass - mass[window][0]) - (cum - cum[window][0]))[window]))
    # Control: the identical quadrature applied to the exact solution measures the metric's own floor.
    ue = exact_solution(xf, tf[window], Da)
    mass_e = np.trapezoid(ue, xf, axis=1)
    src_e = exact_flux_in(tf[window], Da) - Da * mass_e
    cum_e = np.concatenate([[0.0], np.cumsum(0.5 * (src_e[1:] + src_e[:-1]) * np.diff(tf[window]))])
    cons_exact = float(np.max(np.abs((mass_e - mass_e[0]) - cum_e)))
    flux_err = float(np.max(np.abs(fl[window] - exact_flux_in(tf[window], Da)) / np.abs(exact_flux_in(tf[window], Da))))
    return {"Da": Da, "l2_rel": l2, "l2_rel_full": l2_full, "linf": linf, "pde_residual_rms_raw": res_rms,
            "neumann_bc_rms": bc, "ic_rms": ic, "dirichlet_bc_rms": dirichlet, "conservation_err_tau_gt_min": cons,
            "conservation_err_exact_same_quadrature": cons_exact,
            "interface_flux_max_rel_err": flux_err, "inference_s_201x100": infer_s}


def _uq(model, n_samples: int = 200, median: float = 10.0, sigma_ln: float = 0.5, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    das = np.exp(np.log(median) + sigma_ln * rng.standard_normal(n_samples))
    in_range = (das >= 10 ** model.cfg.log10_da_min) & (das <= 10 ** model.cfg.log10_da_max)
    xi = np.linspace(0, 1, 401)
    t0 = time.perf_counter()
    pinn_pen = np.array([penetration_depth(xi, predict_field(model, xi, np.array([0.5]), d)[0]) for d in das])
    pinn_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ref_pen = []
    for d in das:
        r = solve_mol(RDProblem(Da=float(d), tau_end=0.5), nx=400, save_every=0.5)
        ref_pen.append(penetration_depth(r.xi, r.u[-1]))
    mol_s = time.perf_counter() - t0
    ref_pen = np.array(ref_pen)
    q = [5, 50, 95]
    return {"quantity": "penetration depth ξ(u=0.1) at τ=0.5", "Da_lognormal_median": median, "sigma_ln": sigma_ln,
            "n_samples": n_samples, "fraction_in_training_range": float(in_range.mean()),
            "pinn": {"mean": float(pinn_pen.mean()), "std": float(pinn_pen.std()), "quantiles": np.percentile(pinn_pen, q).tolist(), "wall_s": pinn_s},
            "mol_nx400": {"mean": float(ref_pen.mean()), "std": float(ref_pen.std()), "quantiles": np.percentile(ref_pen, q).tolist(), "wall_s": mol_s},
            "max_abs_sample_diff": float(np.max(np.abs(pinn_pen - ref_pen)))}


def _conventional_costs(Da: float) -> dict:
    p = RDProblem(Da=Da, tau_end=1.0)
    out = {}
    for nx in (50, 200):
        r = solve_mol(p, nx=nx)
        ref = exact_solution(r.xi, r.tau[r.tau > TAU_MIN], Da)
        out[f"mol_nx{nx}"] = {"wall_s": r.wall_s, "l2_rel": float(np.linalg.norm(r.u[r.tau > TAU_MIN] - ref) / np.linalg.norm(ref))}
    r = solve_fipy(p, nx=200, dt=1e-3)
    ref = exact_solution(r.xi, r.tau[r.tau > TAU_MIN], Da)
    out["fipy_nx200_dt1e-3"] = {"wall_s": r.wall_s, "l2_rel": float(np.linalg.norm(r.u[r.tau > TAU_MIN] - ref) / np.linalg.norm(ref))}
    return out


def _verdict(in_range: list[dict], ood: list[dict]) -> dict:
    """Decision rule fixed before evaluation: VALIDATED (within training range) iff every in-range
    case has l2_rel < 1e-2, Neumann BC RMS < 1e-2, IC RMS < 1e-2 and conservation error < 1e-2.
    1 % is the accuracy at which the MOL nx=50 reference already operates (see pde_convergence)."""
    ok = all(c["l2_rel"] < 1e-2 and c["neumann_bc_rms"] < 1e-2 and c["ic_rms"] < 1e-2
             and c["conservation_err_tau_gt_min"] < 1e-2 for c in in_range)
    return {"status": "VALIDATED" if ok else "FAILED_VALIDATION", "scope": "Da in training range only",
            "ood_l2_rel": {c["Da"]: c["l2_rel"] for c in ood}, "rule": _verdict.__doc__}


VARIANTS = {
    "v1": PINNConfig(),
    "v2": PINNConfig(residual_weight_power=0.5, adam_iters=40000, lbfgs_iters=3000),
    # v3: v1 plus the global balance-law residual (conservative PINN); evaluation rule unchanged.
    "v3": PINNConfig(lambda_balance=0.1),
    # v3 was designed after v1/v2 failed; an independent seed checks that its verdict is not seed luck.
    "v3_seed2": PINNConfig(lambda_balance=0.1, seed=98765),
    # v4: conservative PINN with balanced transient/hold sampling, calibrated balance weight, and boundary stabilization.
    "v4": PINNConfig(lambda_balance=0.5, lambda_bc=10.0, n_balance=1024, seed=1234),
    "v4_seed2": PINNConfig(lambda_balance=0.5, lambda_bc=10.0, n_balance=1024, seed=98765),
    # v5: Corrected formulation (complete reconstructed solution mass balance, calibrated balance/BC weights, stratified collocation)
    "v5": PINNConfig(lambda_balance=0.5, lambda_bc=1.0, n_balance=512, seed=1234),
    "v5_seed98765": PINNConfig(lambda_balance=0.5, lambda_bc=1.0, n_balance=512, seed=98765),
    "v5_seed42": PINNConfig(lambda_balance=0.5, lambda_bc=1.0, n_balance=512, seed=42),
    "v5_seed2024": PINNConfig(lambda_balance=0.5, lambda_bc=1.0, n_balance=512, seed=2024),
    "v5_seed777": PINNConfig(lambda_balance=0.5, lambda_bc=1.0, n_balance=512, seed=777),
    # v6: Boundary-constrained PINN (exact Dirichlet, Neumann, and IC; redundant soft BC penalty removed)
    "v6": PINNConfig(lambda_balance=0.5, lambda_bc=0.0, n_balance=512, seed=1234),
    "v6_seed98765": PINNConfig(lambda_balance=0.5, lambda_bc=0.0, n_balance=512, seed=98765),
    "v6_seed42": PINNConfig(lambda_balance=0.5, lambda_bc=0.0, n_balance=512, seed=42),
    "v6_seed2024": PINNConfig(lambda_balance=0.5, lambda_bc=0.0, n_balance=512, seed=2024),
    "v6_seed777": PINNConfig(lambda_balance=0.5, lambda_bc=0.0, n_balance=512, seed=777),
}
# Independent-seed replicates of each variant. A variant is usable only if it and all of its
# replicates pass the rule; a variant without replicates is never usable (single runs can be luck).
SEED_REPLICATES = {
    "v1": (),
    "v2": (),
    "v3": ("v3_seed2",),
    "v4": ("v4_seed2",),
    "v5": ("v5_seed98765", "v5_seed42", "v5_seed2024", "v5_seed777"),
    "v6": ("v6_seed98765", "v6_seed42", "v6_seed2024", "v6_seed777"),
}


def family_verdicts(report_dir: Path) -> dict[str, dict]:
    """Seed-robust verdict per variant from the per-run reports in ``report_dir``."""
    out = {}
    for variant, replicates in SEED_REPLICATES.items():
        runs = {}
        for name in (variant, *replicates):
            p = report_dir / f"pinn_verification_{name}.json"
            runs[name] = (json.loads(p.read_text(encoding="utf-8"))["verdict"]["status"] if p.exists()
                          else "NOT_RUN")
        if not replicates:
            status, reason = "NOT_REPLICATED", "no independent-seed replicate declared"
        elif all(s == "VALIDATED" for s in runs.values()):
            status, reason = "VALIDATED", "all seeds pass"
        else:
            status, reason = "FAILED_VALIDATION", "not every seed passes"
        out[variant] = {"status": status, "reason": reason, "runs": runs}
    return out


def run(retrain: bool = False, variant: str = "v1") -> dict:
    device = require_cuda()
    ck_dir = CK_DIR / variant
    ck = ck_dir / "rd_pinn.pt"
    if retrain or not ck.exists():
        meta = train(VARIANTS[variant], ck_dir)
    else:
        meta = json.loads((ck_dir / "training_meta.json").read_text(encoding="utf-8"))
    model = load(ck)
    # reload reproducibility: reload twice and compare outputs bit-for-bit
    m2 = load(ck)
    xi = np.linspace(0, 1, 51); tau = np.linspace(0, 1, 11)
    reload_diff = float(np.max(np.abs(predict_field(model, xi, tau, 10.0) - predict_field(m2, xi, tau, 10.0))))
    in_range = [_metrics_for_da(model, d, device) for d in (1.0, 3.0, 10.0, 30.0, 100.0)]
    intermediate = [_metrics_for_da(model, d, device) for d in (2.0, 5.0, 20.0, 50.0)]
    ood = [_metrics_for_da(model, d, device) for d in (0.3, 300.0)]
    out = {"training": meta, "reload_max_abs_diff": reload_diff, "in_range": in_range,
           "intermediate_in_range": intermediate, "out_of_range": ood,
           "uq": _uq(model), "conventional_costs_Da10": _conventional_costs(10.0)}
    out["verdict"] = _verdict(in_range, ood)
    out["variant"] = variant
    d = REPORTS_DIR / "validation"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"pinn_verification_{variant}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--variant", default="v1", choices=sorted(VARIANTS))
    args = ap.parse_args()
    res = run(args.retrain, args.variant)
    print(json.dumps({k: res[k] for k in ("reload_max_abs_diff", "verdict")}, indent=2))
    for c in res["in_range"] + res["out_of_range"]:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()})
    print(json.dumps(res["uq"], indent=1))
