"""Diffusion-controlled solid-state reaction-progress models under arbitrary temperature programs.

Models (α = reaction extent, r = reactant particle radius, D = product-layer diffusivity)
    D1 parabolic (planar):          g(α) = α²                              = k t
    D3 Jander (sphere):             g(α) = [1 − (1−α)^{1/3}]²             = k t
    D4 Ginstling–Brounshtein:       g(α) = 1 − 2α/3 − (1−α)^{2/3}          = k t
with k(T) = 2 D(T) / r² and D(T) = D0 exp(−Ea / (R T)) (Arrhenius).

Because the rate law is separable, dα/dt = k(T(t)) f(α) with f = 1/g'(α), the exact
non-isothermal solution is g(α(t)) = Θ(t) = ∫₀ᵗ k(T(t')) dt'. We compute Θ by adaptive quadrature
and invert g by bracketing root-finding; an independent ODE integration (solve_ivp) is provided
for verification.

Validity: assumes diffusion through a continuous product layer controls the rate, constant
particle size, no sintering, and that D0/Ea describe that layer. These parameters are material-
specific and are *not* defaulted: without them the model returns ``missing_parameters``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

R = 8.314462618

MODELS = {
    "D1": (lambda a: a * a, lambda a: 2.0 * a),
    "D3": (lambda a: (1 - (1 - a) ** (1 / 3)) ** 2,
           lambda a: (2.0 / 3.0) * (1 - (1 - a) ** (1 / 3)) * (1 - a) ** (-2 / 3)),
    "D4": (lambda a: 1 - 2 * a / 3 - (1 - a) ** (2 / 3),
           lambda a: (2.0 / 3.0) * ((1 - a) ** (-1 / 3) - 1)),
}


@dataclass
class TemperatureProgram:
    """Piecewise-linear T(t): list of (time_s, T_K) knots, time strictly increasing from 0."""
    knots: list[tuple[float, float]]

    def __post_init__(self):
        ts = [k[0] for k in self.knots]
        if len(ts) < 2 or ts[0] != 0 or any(b <= a for a, b in zip(ts, ts[1:])):
            raise ValueError("knots must start at t=0 and be strictly increasing")
        if any(k[1] <= 0 for k in self.knots):
            raise ValueError("temperatures must be positive (K)")

    def T(self, t: float) -> float:
        ts, Ts = zip(*self.knots)
        return float(np.interp(t, ts, Ts))

    @property
    def duration(self) -> float:
        return self.knots[-1][0]

    @staticmethod
    def isothermal_with_ramp(T_hold_K: float, hold_s: float, ramp_K_per_s: float, T_start_K: float = 298.15):
        if ramp_K_per_s <= 0:
            raise ValueError("ramp rate must be positive")
        if T_hold_K <= T_start_K:
            return TemperatureProgram([(0.0, T_hold_K), (max(hold_s, 1.0), T_hold_K)])
        t_ramp = (T_hold_K - T_start_K) / ramp_K_per_s
        return TemperatureProgram([(0.0, T_start_K), (t_ramp, T_hold_K), (t_ramp + hold_s, T_hold_K)])


@dataclass
class KineticsResult:
    status: str
    model: str
    times_s: list[float] = field(default_factory=list)
    alpha: list[float] = field(default_factory=list)
    final_alpha: float | None = None
    time_to_alpha_s: dict[str, float | None] = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    message: str = ""


def rate_constant(T: float, D0_m2_s: float, Ea_J_mol: float, radius_m: float) -> float:
    return 2.0 * D0_m2_s * math.exp(-Ea_J_mol / (R * T)) / radius_m ** 2


def _invert(g, theta: float) -> float:
    if theta <= 0:
        return 0.0
    g_max = g(1.0 - 1e-15)
    if theta >= g_max:
        return 1.0
    return brentq(lambda a: g(a) - theta, 0.0, 1.0 - 1e-15, xtol=1e-14, rtol=1e-12)


def reaction_progress(model: str, program: TemperatureProgram, D0_m2_s: float | None, Ea_J_mol: float | None,
                      radius_m: float | None, n_out: int = 200) -> KineticsResult:
    if model not in MODELS:
        raise ValueError(f"unknown model {model}; choose from {sorted(MODELS)}")
    missing = [n for n, v in (("D0_m2_s", D0_m2_s), ("Ea_J_mol", Ea_J_mol), ("radius_m", radius_m)) if v is None]
    if missing:
        return KineticsResult(status="missing_parameters", model=model,
                              message=f"Material-specific parameters not supplied: {missing}. No defaults are assumed.")
    if D0_m2_s <= 0 or radius_m <= 0 or Ea_J_mol < 0:
        raise ValueError("D0 > 0, radius > 0, Ea >= 0 required")
    g, _ = MODELS[model]
    k = lambda t: rate_constant(program.T(t), D0_m2_s, Ea_J_mol, radius_m)
    ts = np.linspace(0.0, program.duration, n_out)
    knots = [kt for kt, _ in program.knots]
    theta = np.zeros_like(ts)
    for i in range(1, len(ts)):
        pts = [x for x in knots if ts[i - 1] < x < ts[i]]
        val, _ = quad(k, ts[i - 1], ts[i], points=pts or None, limit=200, epsrel=1e-11, epsabs=0.0)
        theta[i] = theta[i - 1] + val
    alpha = np.array([_invert(g, th) for th in theta])
    res = KineticsResult(status="ok", model=model, times_s=ts.tolist(), alpha=alpha.tolist(), final_alpha=float(alpha[-1]),
                         parameters={"D0_m2_s": D0_m2_s, "Ea_J_mol": Ea_J_mol, "radius_m": radius_m},
                         assumptions=["product-layer diffusion control", "constant particle radius",
                                      "Arrhenius D(T)", "no sintering / neck growth"])
    for target in (0.5, 0.9, 0.99):
        idx = np.where(alpha >= target)[0]
        res.time_to_alpha_s[str(target)] = float(ts[idx[0]]) if idx.size else None
    return res


def reaction_progress_ode(model: str, program: TemperatureProgram, D0_m2_s: float, Ea_J_mol: float, radius_m: float,
                          alpha0: float = 1e-6, t_eval: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Independent verification path: integrate dα/dt = k(T) / g'(α) directly (starts at α0 > 0)."""
    g, dg = MODELS[model]
    k = lambda t: rate_constant(program.T(t), D0_m2_s, Ea_J_mol, radius_m)
    t0 = _time_to_theta(g(alpha0), k, program)

    def rhs(t, y):
        a = min(max(y[0], alpha0), 1 - 1e-12)
        return [k(t) / dg(a)]

    knots = [kt for kt, _ in program.knots]
    sol = solve_ivp(rhs, (t0, program.duration), [alpha0], method="LSODA", rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=program.duration / 50)
    if not sol.success:
        raise RuntimeError(sol.message)
    ts = np.linspace(t0, program.duration, 200) if t_eval is None else np.asarray(t_eval, float)
    if ts.size and (ts.min() < t0 - 1e-9 or ts.max() > program.duration + 1e-9):
        raise ValueError(f"t_eval must lie in [{t0:.6g}, {program.duration:.6g}] s (ODE starts at alpha0)")
    return ts, np.clip(sol.sol(ts)[0], 0, 1)


def _time_to_theta(theta_target: float, k, program: TemperatureProgram) -> float:
    f = lambda t: quad(k, 0, t, limit=200)[0] - theta_target
    if f(program.duration) < 0:
        raise ValueError("alpha0 not reached within the program")
    return brentq(f, 0.0, program.duration, xtol=1e-9)
