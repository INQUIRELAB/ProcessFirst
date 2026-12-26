"""Equilibrium condensed assemblage and rigorous vapour-pressure bounds by linear programming.

Setting: pure stoichiometric condensed phases k with ΔfG°_k(T) (JANAF), element inventory b for
the *free* elements F, and optionally elements X whose chemical potentials μ_X are fixed by an
external reservoir (atmosphere). With G'_k = ΔfG°_k − Σ_{x∈X} a_xk μ_x:

1. Assemblage (primal LP):   min Σ_k G'_k n_k   s.t.  Σ_k a_fk n_k = b_f (f ∈ F),  n ≥ 0.
   For pure condensed phases the Gibbs energy is linear in n, so this LP is the exact
   equilibrium (no gas phase in the mass balance: valid when vapour is a negligible fraction of
   the inventory, which the caller checks afterwards with the computed pressures).
2. Potentials (dual feasibility):  Σ_f a_fk μ_f ≤ G'_k for all k, equality for present phases,
   and μ_f ≤ 0 (element activities ≤ 1 relative to the JANAF reference state).
   When the present phases do not pin every μ_f (fewer independent phases than free elements),
   the set of admissible μ is a polytope.
3. For every gas species g:  ln p_g = (Σ_e a_ge μ_e − ΔfG°_g)/RT is linear in μ, so its minimum and
   maximum over the polytope (LP) are rigorous equilibrium bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from synthesis_planner.physics.thermodynamics.gibbs import system_species
from synthesis_planner.physics.thermodynamics.janaf import R, JanafDatabase, default_db

PRESENT_TOL = 1e-9


@dataclass
class VapourBoundsResult:
    status: str
    T_K: float
    free_elements: list[str]
    fixed_potentials_J: dict[str, float]
    assemblage_mol: dict[str, float] = field(default_factory=dict)
    mu_bounds_J: dict[str, tuple[float, float]] = field(default_factory=dict)
    potentials_determined: bool = False
    vapour_bounds_bar: dict[str, tuple[float, float]] = field(default_factory=dict)
    element_vapour_upper_bar: dict[str, float] = field(default_factory=dict)
    element_vapour_lower_bar: dict[str, float] = field(default_factory=dict)
    untabulated_inputs: list[str] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def assemblage_and_vapour_bounds(inventory_mol: dict[str, float], T: float, fixed_potentials_J: dict[str, float] | None = None,
                                 db: JanafDatabase | None = None, p_min_report: float = 1e-30) -> VapourBoundsResult:
    db = db or default_db()
    fixed = dict(fixed_potentials_J or {})
    elements = set(inventory_mol) | set(fixed)
    free = sorted(e for e in inventory_mol if e not in fixed and inventory_mol[e] > 0)
    res = VapourBoundsResult("ok", T, free, fixed, assumptions=[
        "pure stoichiometric condensed phases from NIST-JANAF", "ideal gases, p° = 1 bar",
        "vapour excluded from the mass balance (checked a posteriori by the caller)",
        "phases absent from JANAF are not represented"])
    if not free:
        res.status = "nothing_to_evaluate"
        return res
    cond = [t for t in system_species(db, elements, T, include_gas=False) if set(t.composition) & set(free)]
    gas = system_species(db, elements, T, include_condensed=False)
    if not cond:
        res.status = "missing_data"
        res.message = f"no tabulated condensed phase for {free} at {T} K"
        return res
    Gp = np.array([t.dfG_at(T) - sum(a * fixed[x] for x, a in t.composition.items() if x in fixed) for t in cond])
    A = np.array([[t.composition.get(f, 0.0) for t in cond] for f in free])
    b = np.array([inventory_mol[f] for f in free])
    lp = linprog(Gp, A_eq=A, b_eq=b, bounds=[(0, None)] * len(cond), method="highs")
    if not lp.success:
        res.status = "missing_data"
        uncovered = [f for i, f in enumerate(free) if not A[i].any()]
        res.message = f"inventory cannot be represented by tabulated phases ({lp.message}); uncovered elements: {uncovered}"
        return res
    n = lp.x
    scale = max(b.max(), 1e-30)
    present = n > PRESENT_TOL * scale
    res.assemblage_mol = {cond[i].formula: float(n[i]) for i in np.where(present)[0]}
    res.provenance = [cond[i].provenance() for i in np.where(present)[0]]
    res.potentials_determined = bool(np.linalg.matrix_rank(A[:, present]) == len(free))

    # μ polytope: A_k^T μ ≤ G'_k (all k), = for present, μ ≤ 0
    A_ub, b_ub = A.T, Gp
    A_eq_mu, b_eq_mu = A[:, present].T, Gp[present]
    tol = 1e-7 * max(1.0, float(np.abs(Gp).max()))
    # μ_e ≤ 0 only for elements without a tabulated pure condensed form at T (O, N, H, halogens, noble gases):
    # this is the stated assumption p(X2) ≤ 1 bar. Elements with a condensed elemental table are bounded by it,
    # which correctly allows >1 bar vapour in a closed vessel (e.g. sulfur-rich ampoules).
    has_elemental = {f for f in free if any(len(t.composition) == 1 and f in t.composition for t in cond)}
    bounds = [(None, None) if f in has_elemental else (None, 0.0) for f in free]
    capped = [f for f in free if f not in has_elemental]
    if capped:
        res.assumptions.append(f"p(element reference gas) ≤ 1 bar for {capped} (no condensed elemental phase)")

    def lp_extreme(c) -> tuple[float, float] | None:
        lo = linprog(c, A_ub=A_ub, b_ub=b_ub + tol, A_eq=A_eq_mu, b_eq=b_eq_mu, bounds=bounds, method="highs")
        hi = linprog(-c, A_ub=A_ub, b_ub=b_ub + tol, A_eq=A_eq_mu, b_eq=b_eq_mu, bounds=bounds, method="highs")
        if not (lo.success and hi.success):
            return None
        return float(lo.fun), float(-hi.fun)

    for i, f in enumerate(free):
        c = np.zeros(len(free)); c[i] = 1
        ext = lp_extreme(c)
        if ext is None:
            res.status = "infeasible_potentials"
            res.message = "no element-potential vector satisfies the equilibrium conditions (data inconsistency)"
            return res
        res.mu_bounds_J[f] = ext
    for g in gas:
        if not set(g.composition) & set(free):
            continue
        c = np.array([g.composition.get(f, 0.0) for f in free])
        const = sum(a * fixed[x] for x, a in g.composition.items() if x in fixed) - g.dfG_at(T)
        ext = lp_extreme(c)
        if ext is None:
            continue
        lo_p = math.exp(min((ext[0] + const) / (R * T), 700))
        hi_p = math.exp(min((ext[1] + const) / (R * T), 700))
        if hi_p < p_min_report:
            continue
        res.vapour_bounds_bar[g.formula] = (lo_p, hi_p)
        res.provenance.append(g.provenance())
        for e, a in g.composition.items():
            if e in free:
                res.element_vapour_upper_bar[e] = res.element_vapour_upper_bar.get(e, 0.0) + a * hi_p
                # Σ_g min p_g ≤ min Σ_g p_g, so summed minima remain a valid lower bound.
                res.element_vapour_lower_bar[e] = res.element_vapour_lower_bar.get(e, 0.0) + a * lo_p
    return res
