"""Constrained Gibbs-energy minimisation for ideal-gas + pure-condensed-phase systems.

Problem (closed system, fixed T and total pressure P)
-----------------------------------------------------
    min_n  G/RT = Σ_k n_k g_k  +  Σ_i n_i [ g_i + ln(n_i / N_g) + ln(P / p°) ]
    s.t.   A n = b,   n ≥ 0
where g = ΔfG°(T)/RT (formation basis; element reference potentials cancel under fixed b),
k runs over pure condensed species, i over ideal-gas species, N_g = Σ_i n_i.

The objective is convex, so a KKT point is the global minimum. After optimisation we verify
the KKT conditions explicitly:
    gas species present:          μ_i/RT = Σ_j a_ij λ_j      (stationarity)
    condensed species present:    g_k     = Σ_j a_kj λ_j
    condensed species absent:     g_k − Σ_j a_kj λ_j ≥ 0     (no phase can lower G)
and report the residuals. A result whose KKT residual exceeds the configured tolerance is
returned with status "not_converged" rather than being reported as an equilibrium.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from synthesis_planner.physics.thermodynamics.janaf import R, JanafDatabase, JanafTable, default_db


@dataclass
class EquilibriumResult:
    status: str
    T_K: float
    P_bar: float
    species: list[str]
    phases: list[str]
    moles: list[float]
    gas_mole_fractions: dict[str, float] = field(default_factory=dict)
    element_potentials_RT: dict[str, float] = field(default_factory=dict)
    kkt_stationarity_max: float = float("nan")
    kkt_phase_stability_min: float = float("nan")
    mass_balance_max_residual: float = float("nan")
    G_RT: float = float("nan")
    provenance: list[dict] = field(default_factory=list)
    message: str = ""

    def stable_condensed(self, threshold: float = 1e-9) -> dict[str, float]:
        return {s: n for s, ph, n in zip(self.species, self.phases, self.moles) if ph == "condensed" and n > threshold}

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _objective(n, g, is_gas, lnP):
    gas = is_gas
    ng = n[gas]
    Ng = ng.sum()
    val = float(n @ g)
    if Ng > 0:
        safe = np.maximum(ng, 1e-300)
        val += float(np.sum(ng * (np.log(safe / Ng) + lnP)))
    return val


def _gradient(n, g, is_gas, lnP):
    grad = g.copy()
    ng = np.maximum(n[is_gas], 1e-300)
    Ng = ng.sum()
    grad[is_gas] += np.log(ng / Ng) + lnP
    return grad


def _newton_element_potentials(A, bvec, g, is_gas, lnP, active0, lam0, Ng0, max_iter=200, tol=1e-12):
    """Element-potential Newton method (RAND / Gordon–McBride) with active-set phase updates.

    Unknowns: element potentials λ (dimensionless), ν = ln N_g, active condensed amounts n_c.
        F_j = N_g Σ_i a_ij x_i + Σ_k a_kj n_k − b_j = 0,   x_i = exp(a_i·λ − g_i − ln P)
        F_s = Σ_i x_i − 1 = 0
        F_k = a_k·λ − g_k = 0                         (k active condensed)
    Returns (n, λ, converged, iterations).
    """
    m = A.shape[0]
    gas = np.where(is_gas)[0]
    cond = np.where(~is_gas)[0]
    active = [k for k in cond if active0[k]]
    lam, nu = lam0.copy(), np.log(max(Ng0, 1e-30))
    n_c = {k: 0.0 for k in active}
    total_iter = 0
    for _outer in range(4 * len(cond) + 4):
        for it in range(max_iter):
            total_iter += 1
            Ag = A[:, gas]
            x = np.exp(np.clip(Ag.T @ lam - g[gas] - lnP, -745, 50))
            Ng = np.exp(nu)
            Ac = A[:, active] if active else np.zeros((m, 0))
            nc = np.array([n_c[k] for k in active])
            F = np.concatenate([Ng * (Ag @ x) + (Ac @ nc if active else 0.0) - bvec, [x.sum() - 1.0],
                                Ac.T @ lam - g[active] if active else []])
            if np.max(np.abs(F)) < tol * max(1.0, bvec.max()):
                break
            p = len(active)
            J = np.zeros((m + 1 + p, m + 1 + p))
            J[:m, :m] = Ng * (Ag * x) @ Ag.T
            J[:m, m] = Ng * (Ag @ x)
            J[:m, m + 1:] = Ac
            J[m, :m] = Ag @ x
            J[m + 1:, :m] = Ac.T
            try:
                d = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                d = np.linalg.lstsq(J, -F, rcond=None)[0]
            step = 1.0
            max_dl = np.max(np.abs(d[:m + 1]))
            if max_dl > 2.0:
                step = 2.0 / max_dl
            lam = lam + step * d[:m]
            nu = nu + step * d[m]
            for i, k in enumerate(active):
                n_c[k] += step * d[m + 1 + i]
        # active-set update
        neg = [k for k in active if n_c[k] < -1e-14 * max(1.0, bvec.max())]
        if neg:
            worst = min(neg, key=lambda k: n_c[k])
            active.remove(worst); n_c.pop(worst)
            continue
        inactive = [k for k in cond if k not in active]
        if inactive:
            dg = g[inactive] - A[:, inactive].T @ lam
            j = int(np.argmin(dg))
            if dg[j] < -1e-10:
                active.append(inactive[j]); n_c[inactive[j]] = 0.0
                continue
        break
    x = np.exp(np.clip(A[:, gas].T @ lam - g[gas] - lnP, -745, 50))
    n = np.zeros(A.shape[1])
    n[gas] = np.exp(nu) * x
    for k in active:
        n[k] = max(n_c[k], 0.0)
    resid = np.max(np.abs(A @ n - bvec)) / max(1.0, bvec.max())
    return n, lam, bool(resid < 1e-10), total_iter


def minimize_gibbs(species: list[JanafTable], b: dict[str, float], T: float, P_bar: float = 1.0,
                   kkt_tol: float = 1e-8, n_starts: int = 4, seed: int = 0) -> EquilibriumResult:
    els = sorted(b)
    for t in species:
        extra = set(t.composition) - set(els)
        if extra:
            raise ValueError(f"Species {t.formula} contains elements {extra} not in the element inventory")
    A = np.array([[t.composition.get(e, 0.0) for t in species] for e in els])
    bvec = np.array([b[e] for e in els], dtype=float)
    g = np.array([t.dfG_at(T) / (R * T) for t in species])
    is_gas = np.array([t.is_gas for t in species])
    lnP = np.log(P_bar / 1.0)
    names = [t.formula for t in species]
    phases = ["gas" if x else "condensed" for x in is_gas]

    rng = np.random.default_rng(seed)
    best = None
    scale = max(bvec.max(), 1e-12)
    for s in range(n_starts):
        # Feasible-ish start: least-squares non-negative solution plus small positive jitter.
        x0 = np.linalg.lstsq(A, bvec, rcond=None)[0]
        x0 = np.clip(x0, 0, None) + scale * 1e-3 * (1 + rng.random(len(species)))
        res = minimize(_objective, x0, args=(g, is_gas, lnP), jac=_gradient, method="SLSQP",
                       bounds=[(0, None)] * len(species),
                       constraints=[{"type": "eq", "fun": lambda n: A @ n - bvec, "jac": lambda n: A}],
                       options={"ftol": 1e-14, "maxiter": 2000})
        if best is None or (res.success and res.fun < best.fun):
            best = res
    n = np.clip(best.x, 0, None)
    solver = "slsqp"
    newton_ok = False
    if is_gas.any():
        # Polish with the element-potential Newton method, started from the SLSQP estimate.
        present0 = n > 1e-10 * scale
        mu0 = g.copy()
        Ng0 = n[is_gas].sum()
        gi = np.where(is_gas)[0]
        if Ng0 > 0:
            mu0[gi] = g[gi] + np.log(np.maximum(n[gi], 1e-300) / Ng0) + lnP
        idx0 = np.where(present0)[0]
        lam0 = np.linalg.lstsq(A[:, idx0].T, mu0[idx0], rcond=None)[0] if idx0.size else np.zeros(len(els))
        n_new, _, newton_ok, iters = _newton_element_potentials(A, bvec, g, is_gas, lnP, present0, lam0, max(Ng0, 1e-6 * scale))
        if newton_ok:
            n, solver = n_new, f"slsqp+newton({iters} it)"
    out = EquilibriumResult(status="ok", T_K=T, P_bar=P_bar, species=names, phases=phases, moles=n.tolist(),
                            G_RT=float(_objective(n, g, is_gas, lnP)),
                            provenance=[t.provenance() for t in species],
                            message=f"solver={solver}; slsqp: {best.message}")
    out.mass_balance_max_residual = float(np.max(np.abs(A @ n - bvec)) / scale)

    # ---------------- KKT verification (independent of how n was obtained)
    mu = g.copy()
    Ng = n[is_gas].sum()
    present = np.where(is_gas, n > 0, n > 1e-12 * scale)
    if Ng > 0:
        gas_idx = np.where(is_gas & (n > 0))[0]
        mu[gas_idx] = g[gas_idx] + np.log(n[gas_idx] / Ng) + lnP
        out.gas_mole_fractions = {names[i]: float(n[i] / Ng) for i in gas_idx if n[i] / Ng > 1e-30}
    idx = np.where(present)[0]
    lam, *_ = np.linalg.lstsq(A[:, idx].T, mu[idx], rcond=None)
    out.element_potentials_RT = {e: float(l) for e, l in zip(els, lam)}
    station = mu[idx] - A[:, idx].T @ lam
    out.kkt_stationarity_max = float(np.max(np.abs(station))) if idx.size else 0.0
    absent_cond = np.where(~present & ~is_gas)[0]
    if absent_cond.size:
        out.kkt_phase_stability_min = float(np.min(g[absent_cond] - A[:, absent_cond].T @ lam))
    else:
        out.kkt_phase_stability_min = 0.0
    if (out.kkt_stationarity_max > kkt_tol or out.kkt_phase_stability_min < -kkt_tol
            or out.mass_balance_max_residual > 1e-8):
        out.status = "not_converged"
        out.message += (f" | KKT check failed: stationarity={out.kkt_stationarity_max:.2e}, "
                        f"phase_stability_min={out.kkt_phase_stability_min:.2e}, "
                        f"mass_balance={out.mass_balance_max_residual:.2e}")
    return out


def system_species(db: JanafDatabase, elements: set[str], T: float, include_gas: bool = True,
                   include_condensed: bool = True) -> list[JanafTable]:
    """Every JANAF neutral species in the chemical system that is tabulated at T.

    For each formula only the most stable condensed table at T is kept (lowest ΔfG°), plus the gas.
    """
    chosen: dict[tuple[str, str], JanafTable] = {}
    for t in db.tables.values():
        if not t.composition or not set(t.composition) <= elements or t.is_mixed_phase_reference:
            continue
        if not (t.T_range[0] <= T <= t.T_range[1]) or not np.isfinite(t.dfG_at(T)):
            continue
        kind = "gas" if t.is_gas else "condensed"
        if (kind == "gas" and not include_gas) or (kind == "condensed" and not include_condensed):
            continue
        # Gas molecules are distinct species even when their reduced formulas coincide (S2 vs S8, O2 vs O3);
        # condensed tables of one compound share the reduced formula.
        key = (t.formula if kind == "gas" else t.reduced, kind)
        if key not in chosen or t.dfG_at(T) < chosen[key].dfG_at(T):
            chosen[key] = t
    return list(chosen.values())
