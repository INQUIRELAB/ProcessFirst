"""Numerical verification of the conventional reaction–diffusion solvers against the exact solution.

Outputs ``reports/validation/pde_convergence.json`` with errors, observed orders and
conservation residuals. Errors are measured for τ > τ_min to exclude the initial-time corner
singularity (u jumps from 0 to 1 at ξ = 0), where every discretisation loses formal order; the
full-window error is also reported. The FiPy spatial order is reported both raw (fixed dt) and
with Richardson extrapolation in time, which removes the implicit-Euler time-error floor.
Symmetrically, the FiPy temporal order is reported against the exact solution (which saturates at
the nx = 400 spatial error once dt is small, notably for thin layers at large Da) and as
self-convergence against a Richardson-in-time reference on the same grid (spatial error cancels).
"""

from __future__ import annotations

import json
import logging
import math

import numpy as np

from synthesis_planner.paths import REPORTS_DIR
from synthesis_planner.physics.diffusion.reaction_diffusion import (
    RDProblem, SolverResult, conservation_error, l2_rel_error, solve_fipy, solve_mol)

log = logging.getLogger(__name__)
TAU_MIN = 0.05
EXTRAP_DT = 1e-4
TIME_NX = 400


def _time_extrapolated_fipy(p: RDProblem, nx: int, dt: float) -> SolverResult:
    """Richardson extrapolation in time, 2u(dt/2) - u(dt): cancels the O(dt) implicit-Euler error so
    the remaining error is spatial (plus O(dt^2)). The raw spatial study at fixed dt saturates at the
    first-order time-error floor on fine grids."""
    a, b = solve_fipy(p, nx=nx, dt=dt), solve_fipy(p, nx=nx, dt=dt / 2)
    if not np.allclose(a.tau, b.tau, rtol=0, atol=1e-12):
        raise RuntimeError("time-extrapolation requires identical output times")
    return SolverResult(a.xi, a.tau, 2 * b.u - a.u, 2 * b.flux_in - a.flux_in, a.wall_s + b.wall_s,
                        "fipy_fv_implicit_euler_richardson_time", nx, dt)


def _l2_rel_diff(a: SolverResult, ref: SolverResult) -> float:
    """Relative L2 difference over τ > τ_min between two solutions on the same grid and output times."""
    if a.xi.shape != ref.xi.shape or not np.allclose(a.tau, ref.tau, rtol=0, atol=1e-12):
        raise RuntimeError("self-convergence requires identical grids and output times")
    mask = ref.tau > TAU_MIN
    return float(np.linalg.norm(a.u[mask] - ref.u[mask]) / np.linalg.norm(ref.u[mask]))


def _orders(hs, errs):
    return [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(errs) - 1)]


def run(das=(1.0, 10.0, 100.0), nxs=(25, 50, 100, 200, 400), dts=(1e-2, 5e-3, 2.5e-3, 1.25e-3, 6.25e-4)) -> dict:
    out = {"tau_min": TAU_MIN, "cases": []}
    for Da in das:
        p = RDProblem(Da=Da, tau_end=1.0)
        case = {"Da": Da, "mol_space": [], "fipy_space": [], "fipy_space_extrap": [], "fipy_time": [],
                "fipy_time_self": []}
        for nx in nxs:
            r = solve_mol(p, nx=nx, rtol=1e-10, atol=1e-12)
            case["mol_space"].append({"nx": nx, "l2_rel": l2_rel_error(r, Da, TAU_MIN), "l2_rel_full": l2_rel_error(r, Da),
                                      "conservation": conservation_error(r, Da), "wall_s": r.wall_s})
        for nx in nxs:
            r = solve_fipy(p, nx=nx, dt=2e-5)
            case["fipy_space"].append({"nx": nx, "dt": 2e-5, "l2_rel": l2_rel_error(r, Da, TAU_MIN),
                                       "conservation": conservation_error(r, Da), "wall_s": r.wall_s})
            r = _time_extrapolated_fipy(p, nx, EXTRAP_DT)
            case["fipy_space_extrap"].append({"nx": nx, "dt_pair": [EXTRAP_DT, EXTRAP_DT / 2],
                                              "l2_rel": l2_rel_error(r, Da, TAU_MIN), "wall_s": r.wall_s})
        time_ref = _time_extrapolated_fipy(p, TIME_NX, dts[-1] / 4)
        for dt in dts:
            r = solve_fipy(p, nx=TIME_NX, dt=dt)
            case["fipy_time"].append({"nx": TIME_NX, "dt": dt, "l2_rel": l2_rel_error(r, Da, TAU_MIN),
                                      "conservation": conservation_error(r, Da), "wall_s": r.wall_s})
            case["fipy_time_self"].append({"nx": TIME_NX, "dt": dt, "l2_rel": _l2_rel_diff(r, time_ref),
                                           "reference": f"Richardson-in-time FiPy, nx={TIME_NX}, dt={dts[-1] / 4:g}/2"})
        hs = [1.0 / nx for nx in nxs]
        case["mol_space_orders"] = _orders(hs, [c["l2_rel"] for c in case["mol_space"]])
        case["fipy_space_orders"] = _orders(hs, [c["l2_rel"] for c in case["fipy_space"]])
        case["fipy_space_extrap_orders"] = _orders(hs, [c["l2_rel"] for c in case["fipy_space_extrap"]])
        case["fipy_time_orders"] = _orders(list(dts), [c["l2_rel"] for c in case["fipy_time"]])
        case["fipy_time_self_orders"] = _orders(list(dts), [c["l2_rel"] for c in case["fipy_time_self"]])
        out["cases"].append(case)
        log.info("Da=%g MOL orders %s | FiPy space %s | FiPy space (time-extrapolated) %s | FiPy time %s | "
                 "FiPy time (self-convergence) %s", Da,
                 np.round(case["mol_space_orders"], 2), np.round(case["fipy_space_orders"], 2),
                 np.round(case["fipy_space_extrap_orders"], 2), np.round(case["fipy_time_orders"], 2),
                 np.round(case["fipy_time_self_orders"], 2))
    d = REPORTS_DIR / "validation"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pde_convergence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    res = run()
    for c in res["cases"]:
        print("Da", c["Da"])
        for k in ("mol_space", "fipy_space", "fipy_space_extrap", "fipy_time", "fipy_time_self"):
            print(" ", k, [(e.get("nx"), e.get("dt"), f"{e['l2_rel']:.2e}",
                            f"{e['conservation']:.1e}" if "conservation" in e else "-") for e in c[k]])
            print("   orders", np.round(c[f"{k}_orders"], 2))
