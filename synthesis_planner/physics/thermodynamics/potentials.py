"""Element chemical potentials, phase predominance and equilibrium vapour pressures.

Relations (ideal gases, pure condensed phases, p° = 1 bar)
--------------------------------------------------------
Fixed gas species i with partial pressure p_i fixes a linear combination of element potentials:
    Σ_j a_ij μ_j = ΔfG°_i(T) + RT ln(p_i / p°)
For a cation M whose other constituents have fixed potentials, the stable condensed phase
minimises the potential per M atom:
    φ_k = [ΔfG°_k(T) − Σ_{x≠M} a_kx μ_x] / a_kM ,      μ_M = min_k φ_k
Equilibrium partial pressure of any gas species g over that assemblage:
    ln(p_g / p°) = [Σ_j a_gj μ_j − ΔfG°_g(T)] / RT
These are exact equilibrium consequences of the input data. They say nothing about rates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from synthesis_planner.physics.thermodynamics.janaf import (
    R, JanafDatabase, MissingThermoData, OutOfRangeError, default_db)


@dataclass
class GasPotentialSpec:
    """Partial pressures (bar) of gas species that are held fixed by the atmosphere/reservoir."""
    partial_pressures_bar: dict[str, float]


def element_potentials(T: float, spec: GasPotentialSpec, db: JanafDatabase | None = None) -> tuple[dict[str, float], list[dict]]:
    """Solve Σ_j a_ij μ_j = ΔfG°_i + RT ln p_i for the elements fixed by the gas spec (J/mol)."""
    db = db or default_db()
    rows, rhs, prov = [], [], []
    els: list[str] = []
    for f, p in spec.partial_pressures_bar.items():
        if p <= 0:
            raise ValueError(f"partial pressure of {f} must be positive, got {p}")
        t = db.get(f, "gas", T=T)
        prov.append(t.provenance())
        for e in t.composition:
            if e not in els:
                els.append(e)
        rows.append(t.composition)
        rhs.append(t.dfG_at(T) + R * T * math.log(p))
    A = np.array([[r.get(e, 0.0) for e in els] for r in rows])
    if np.linalg.matrix_rank(A) < len(els):
        raise ValueError(f"Gas specification {list(spec.partial_pressures_bar)} does not fix all of {els}")
    mu, *_ = np.linalg.lstsq(A, np.array(rhs), rcond=None)
    resid = float(np.max(np.abs(A @ mu - np.array(rhs)))) if len(rhs) else 0.0
    if resid > 1e-6 * max(1.0, float(np.max(np.abs(rhs)))):
        raise ValueError("Over-determined gas specification is internally inconsistent (not in mutual equilibrium)")
    return dict(zip(els, mu.tolist())), prov


@dataclass
class PredominanceResult:
    status: str
    T_K: float
    cation: str
    fixed_potentials_J: dict[str, float]
    stable_phase: str | None = None
    phase_potentials_kJ_per_cation: dict[str, float] = field(default_factory=dict)
    margin_kJ_to_next: float | None = None
    vapour_pressures_bar: dict[str, float] = field(default_factory=dict)
    cation_total_vapour_bar: float | None = None
    provenance: list[dict] = field(default_factory=list)
    candidates_missing_data: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class StabilityWindow:
    status: str
    T_K: float
    phase: str
    cation: str
    anion: str
    mu_anion_bounds_J: tuple[float, float] | None = None   # relative to the anion's JANAF reference state
    bounding_phases: tuple[str, str] | None = None
    vapour_at_bounds_bar: dict[str, dict[str, float]] = field(default_factory=dict)
    equivalent_anion_gas_pressure_bar: dict[str, float] = field(default_factory=dict)
    provenance: list[dict] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def stability_window(phase: str, anion: str, T: float, db: JanafDatabase | None = None) -> StabilityWindow:
    """Interval of μ_anion over which binary phase M_aX_b is stable vs. all tabulated M–X phases.

    Ceiling: μ_X ≤ 0 (pure element X in its reference state). Floor: μ_M ≤ 0, i.e. coexistence with
    pure M, unless another M-rich compound bounds it first. Vapour pressures of every tabulated
    gas species of {M, X} are evaluated at both bounds, giving a rigorous range for a closed system
    whose anion potential is not externally fixed (e.g. a sealed or evacuated ampoule).
    """
    db = db or default_db()
    try:
        t = db.get(phase, "condensed", T=T)
    except (MissingThermoData, OutOfRangeError) as exc:
        return StabilityWindow("missing_data", T, phase, "", anion, message=str(exc))
    els = set(t.composition)
    if anion not in els or len(els) != 2:
        return StabilityWindow("unsupported", T, phase, "", anion, message="only binary M–X phases are supported")
    cation = next(e for e in els if e != anion)
    a, b = t.composition[cation], t.composition[anion]
    G_t = t.dfG_at(T)
    # μ_M = (G_t − b μ_X)/a on the target's stability line. Competing phase k with (a_k, b_k):
    # stable target requires a_k μ_M + b_k μ_X ≤ G_k  →  linear constraint in μ_X.
    lo, hi = -math.inf, 0.0
    lo_by, hi_by = None, f"{anion}(reference)"
    # pure cation: μ_M ≤ 0  →  (G_t − b μ_X)/a ≤ 0  →  μ_X ≥ G_t / b
    lo, lo_by = G_t / b, f"{cation}(metal)"
    for k in db.species_in_system({cation, anion}, phase="condensed"):
        if k.reduced == t.reduced or cation not in k.composition or anion not in k.composition:
            continue
        if not (k.T_range[0] <= T <= k.T_range[1]):
            continue
        ak, bk = k.composition[cation], k.composition[anion]
        Gk = k.dfG_at(T)
        coef = bk - ak * b / a          # coefficient of μ_X after substituting μ_M
        rhs = Gk - ak * G_t / a
        if abs(coef) < 1e-12:
            continue
        bound = rhs / coef
        if coef > 0 and bound < hi:     # anion-richer competitor caps μ_X
            hi, hi_by = bound, k.reduced
        elif coef < 0 and bound > lo:   # anion-poorer competitor floors μ_X
            lo, lo_by = bound, k.reduced
    res = StabilityWindow("ok", T, t.reduced, cation, anion, provenance=[t.provenance()])
    if lo > hi:
        res.status = "unstable"
        res.message = f"{phase} has no stability window at {T} K among tabulated phases ({lo_by} / {hi_by})"
        return res
    res.mu_anion_bounds_J = (lo, hi)
    res.bounding_phases = (lo_by, hi_by)
    for label, mu_x in (("anion_poor", lo), ("anion_rich", hi)):
        mu = {anion: mu_x, cation: (G_t - b * mu_x) / a}
        vp = {}
        for g in db.species_in_system({cation, anion}, phase="gas"):
            if not (g.T_range[0] <= T <= g.T_range[1]):
                continue
            ln_p = (sum(n * mu[e] for e, n in g.composition.items()) - g.dfG_at(T)) / (R * T)
            p = math.exp(min(ln_p, 700))
            if p > 1e-30:
                vp[g.formula] = p
        res.vapour_at_bounds_bar[label] = vp
        diatomic = f"{anion}2"
        if diatomic in vp:
            res.equivalent_anion_gas_pressure_bar[label] = vp[diatomic]
    return res


def predominance(cation: str, T: float, spec: GasPotentialSpec, candidate_phases: list[str] | None = None,
                 include_vapour: bool = True, db: JanafDatabase | None = None) -> PredominanceResult:
    """Stable condensed phase of ``cation`` under fixed gas potentials, plus vapour pressures."""
    db = db or default_db()
    mu_fixed, prov = element_potentials(T, spec, db)
    allowed = {cation} | set(mu_fixed)
    res = PredominanceResult(status="ok", T_K=T, cation=cation, fixed_potentials_J=mu_fixed, provenance=prov)
    phases = {}
    pool = (candidate_phases if candidate_phases is not None else
            sorted({t.reduced for t in db.tables.values() if t.is_condensed and not t.is_mixed_phase_reference
                    and t.composition and cation in t.composition and set(t.composition) <= allowed}))
    for f in pool:
        try:
            t = db.get(f, "condensed", T=T)
        except (MissingThermoData, OutOfRangeError) as exc:
            res.candidates_missing_data.append(f"{f}: {exc}")
            continue
        if not set(t.composition) <= allowed:
            continue
        phi = (t.dfG_at(T) - sum(a * mu_fixed[e] for e, a in t.composition.items() if e != cation)) / t.composition[cation]
        phases[t.reduced] = (phi, t)
    if not phases:
        res.status = "missing_data"
        res.message = f"No condensed {cation}-bearing phase tabulated at {T} K within elements {sorted(allowed)}"
        return res
    ranked = sorted(phases.items(), key=lambda kv: kv[1][0])
    res.stable_phase = ranked[0][0]
    res.phase_potentials_kJ_per_cation = {k: v[0] / 1000 for k, v in ranked}
    res.margin_kJ_to_next = (ranked[1][1][0] - ranked[0][1][0]) / 1000 if len(ranked) > 1 else None
    res.provenance += [v[1].provenance() for _, v in ranked[:3]]
    if include_vapour:
        mu = dict(mu_fixed)
        mu[cation] = ranked[0][1][0]
        total = 0.0
        for t in db.tables.values():
            if not t.is_gas or not t.composition or cation not in t.composition or not set(t.composition) <= set(mu):
                continue
            if not (t.T_range[0] <= T <= t.T_range[1]):
                continue
            ln_p = (sum(a * mu[e] for e, a in t.composition.items()) - t.dfG_at(T)) / (R * T)
            p = math.exp(min(ln_p, 700))
            if p > 1e-30:
                res.vapour_pressures_bar[t.formula] = p
                total += t.composition[cation] * p
                res.provenance.append(t.provenance())
        res.cation_total_vapour_bar = total
    return res
