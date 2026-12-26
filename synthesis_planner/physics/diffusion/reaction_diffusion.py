"""1-D reaction–diffusion of a species penetrating a reacting layer.

Dimensional problem
-------------------
    ∂c/∂t = D ∂²c/∂x² − k c ,   0 < x < L, t > 0
    c(0, t) = c_s           (interface held at surface concentration, Dirichlet)
    ∂c/∂x (L, t) = 0        (impermeable back face / symmetry plane, Neumann)
    c(x, 0) = 0
Variables: c [mol m⁻³], x [m], t [s]; parameters D [m² s⁻¹] (Arrhenius: D = D0 exp(−Ea/RT)),
k [s⁻¹] first-order consumption rate, L [m], c_s [mol m⁻³].

Non-dimensionalisation: u = c/c_s, ξ = x/L, τ = D t / L², Da = k L² / D  →
    u_τ = u_ξξ − Da u ,  u(0,τ)=1, u_ξ(1,τ)=0, u(ξ,0)=0.

Exact solution (eigenfunction expansion about the steady state)
    u_s(ξ) = cosh(√Da (1−ξ)) / cosh(√Da)
    u(ξ,τ) = u_s(ξ) − Σ_n a_n exp(−(λ_n² + Da) τ) sin(λ_n ξ),  λ_n = (n + ½)π,
    a_n = 2 ∫₀¹ u_s(ξ) sin(λ_n ξ) dξ.

Global balance (conservation check)
    d/dτ ∫₀¹ u dξ = −u_ξ(0,τ) − Da ∫₀¹ u dξ.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, solve_ivp


@dataclass(frozen=True)
class RDProblem:
    Da: float
    tau_end: float = 1.0

    @staticmethod
    def from_dimensional(D: float, k: float, L: float, t_end: float) -> "RDProblem":
        if D <= 0 or k < 0 or L <= 0 or t_end <= 0:
            raise ValueError("D > 0, k >= 0, L > 0, t_end > 0 required")
        return RDProblem(Da=k * L * L / D, tau_end=D * t_end / (L * L))


# ----------------------------------------------------------------------------- exact solution

def steady_state(xi: np.ndarray, Da: float) -> np.ndarray:
    s = math.sqrt(Da)
    return np.cosh(s * (1.0 - xi)) / math.cosh(s)


def steady_state_mass(Da: float) -> float:
    """Integrated mass at steady state: M_ss = ∫₀¹ u_s(ξ) dξ = tanh(√Da) / √Da."""
    s = math.sqrt(Da)
    return math.tanh(s) / s


def _coefficients(Da: float, n_terms: int) -> np.ndarray:
    """Exact analytical Fourier coefficients: a_n = 2 ∫₀¹ u_s(ξ) sin(λ_n ξ) dξ = 2 λ_n / (λ_n² + Da)."""
    lam = (np.arange(n_terms) + 0.5) * math.pi
    return 2.0 * lam / (lam ** 2 + Da)


def exact_solution(xi: np.ndarray, tau: np.ndarray, Da: float, n_terms: int = 400) -> np.ndarray:
    """u(ξ, τ) on the outer product grid (len(tau), len(xi)).

    Truncation error control: for N terms and τ >= τ_min, the tail remainder satisfies
    |R_N(ξ, τ)| <= ∑_{n=N}^∞ (2 / λ_n) exp(-(λ_n² + Da) τ) <= (1 / √(π τ)) erfc(√(π τ) (N - ½)).
    For N = 400 and τ >= 0.001, this bound is < 1e-16 (below floating-point machine precision).
    """
    xi = np.asarray(xi, float)
    tau = np.atleast_1d(np.asarray(tau, float))
    lam = (np.arange(n_terms) + 0.5) * math.pi
    a = _coefficients(Da, n_terms)
    us = steady_state(xi, Da)
    decay = np.exp(-np.outer(tau, lam ** 2 + Da))           # (nt, n)
    modes = np.sin(np.outer(lam, xi))                         # (n, nx)
    return us[None, :] - (decay * a[None, :]) @ modes


def exact_flux_in(tau: np.ndarray, Da: float, n_terms: int = 400) -> np.ndarray:
    """−u_ξ(0, τ): inward flux at the interface."""
    lam = (np.arange(n_terms) + 0.5) * math.pi
    a = _coefficients(Da, n_terms)
    s = math.sqrt(Da)
    dus0 = -s * math.tanh(s)
    return -(dus0 - np.exp(-np.outer(np.atleast_1d(tau), lam ** 2 + Da)) @ (a * lam))


# ----------------------------------------------------------------------------- FiPy (finite volume)

@dataclass
class SolverResult:
    xi: np.ndarray
    tau: np.ndarray
    u: np.ndarray            # (nt, nx)
    flux_in: np.ndarray      # (nt,)
    wall_s: float
    method: str
    nx: int
    dt: float | None = None
    mass: np.ndarray | None = None        # ∫u dξ with the scheme's own quadrature
    cum_source: np.ndarray | None = None  # ∫₀^τ (flux_in − Da ∫u) dτ' accumulated by the scheme


def solve_fipy(p: RDProblem, nx: int = 200, dt: float = 1e-4, save_every: float = 0.01) -> SolverResult:
    """Implicit-Euler finite-volume solution with FiPy (cell-centred, 2nd order in space, 1st in time)."""
    from fipy import CellVariable, DiffusionTerm, Grid1D, ImplicitSourceTerm, TransientTerm
    from fipy.solvers import LinearLUSolver

    # FiPy's default iterative solver stops at a loose tolerance, producing a resolution-independent
    # error floor (measured: 0.4-0.8 % for Da=10); a direct solve makes the discretisation error the only error.
    solver = LinearLUSolver(tolerance=1e-14)
    t0 = time.perf_counter()
    mesh = Grid1D(nx=nx, dx=1.0 / nx)
    u = CellVariable(mesh=mesh, value=0.0)
    u.constrain(1.0, mesh.facesLeft)
    # right face: FiPy default is no-flux (homogeneous Neumann)
    eq = TransientTerm() == DiffusionTerm(coeff=1.0) - ImplicitSourceTerm(coeff=p.Da)
    n_steps = int(round(p.tau_end / dt))
    stride = max(1, int(round(save_every / dt)))
    taus, us, fl, ms, cs = [0.0], [np.array(u.value)], [0.0], [0.0], [0.0]
    xc = np.array(mesh.cellCenters[0])
    h = 1.0 / nx
    cum = 0.0
    for step in range(1, n_steps + 1):
        eq.solve(var=u, dt=dt, solver=solver)
        val = np.array(u.value)
        # inward flux through the Dirichlet face, using FiPy's half-cell face gradient
        flux = (1.0 - val[0]) / (xc[0] - 0.0)
        mass = val.sum() * h
        cum += dt * (flux - p.Da * mass)  # exact discrete balance of implicit Euler FV
        if step % stride == 0 or step == n_steps:
            taus.append(step * dt); us.append(val); fl.append(flux); ms.append(mass); cs.append(cum)
    return SolverResult(xc, np.array(taus), np.vstack(us), np.array(fl), time.perf_counter() - t0,
                        "fipy_fv_implicit_euler", nx, dt, np.array(ms), np.array(cs))


# ----------------------------------------------------------------------------- SciPy method of lines

def solve_mol(p: RDProblem, nx: int = 200, save_every: float = 0.01, rtol: float = 1e-8, atol: float = 1e-10) -> SolverResult:
    """Vertex-centred 2nd-order finite differences + BDF time integration (independent of FiPy)."""
    from scipy.sparse import diags

    t0 = time.perf_counter()
    h = 1.0 / nx
    xi = np.linspace(0.0, 1.0, nx + 1)
    n = nx  # unknowns at nodes 1..nx (node 0 is Dirichlet)
    main = np.full(n, -2.0)
    upper = np.ones(n - 1)
    lower = np.ones(n - 1)
    lower[-1] = 2.0  # ghost-node Neumann at ξ=1: u_{N+1} = u_{N-1}
    Lap = diags([lower, main, upper], [-1, 0, 1], format="csr") / h ** 2
    bc = np.zeros(n)
    bc[0] = 1.0 / h ** 2
    J = (Lap - p.Da * diags([np.ones(n)], [0])).tocsr()
    # Trapezoid weights on nodes 1..N (node 0 has u=1 and weight h/2).
    w = np.full(n, h)
    w[-1] = h / 2

    def flux_of(y):
        return -(-3.0 * 1.0 + 4.0 * y[0] - y[1]) / (2 * h)

    def rhs(_t, z):
        y = z[:-1]
        mass = w @ y + 0.5 * h
        return np.concatenate([J @ y + bc, [flux_of(y) - p.Da * mass]])

    from scipy.sparse import bmat, csr_matrix

    gflux = np.zeros(n); gflux[0] = -4.0 / (2 * h); gflux[1] = 1.0 / (2 * h)
    Jz = bmat([[J, csr_matrix((n, 1))],
               [csr_matrix((gflux - p.Da * w).reshape(1, -1)), csr_matrix((1, 1))]], format="csc")
    t_eval = np.linspace(0, p.tau_end, int(round(p.tau_end / save_every)) + 1)
    sol = solve_ivp(rhs, (0.0, p.tau_end), np.zeros(n + 1), method="BDF", jac=Jz, t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"MOL integration failed: {sol.message}")
    Y = sol.y[:-1].T
    U = np.hstack([np.ones((len(sol.t), 1)), Y])
    U[0, 0] = 0.0  # initial condition at t=0 (BC applies for t>0)
    flux = np.array([flux_of(y) for y in Y]); flux[0] = 0.0
    mass = Y @ w + 0.5 * h; mass[0] = 0.0
    cum = sol.y[-1]
    return SolverResult(xi, sol.t, U, flux, time.perf_counter() - t0, "scipy_mol_bdf", nx, None, mass, cum)


# ----------------------------------------------------------------------------- diagnostics

def conservation_error(res: SolverResult, Da: float) -> float:
    """Max over saved times of |∫u(τ) − ∫₀^τ (flux_in − Da ∫u) dτ'|.

    Uses the solver's own accumulated balance when available (measures the scheme's discrete
    conservation); otherwise falls back to trapezoid quadrature of the saved snapshots.
    """
    if res.mass is not None and res.cum_source is not None:
        return float(np.max(np.abs(res.mass - res.cum_source)))
    mass = np.trapezoid(res.u, res.xi, axis=1)
    src = res.flux_in - Da * mass
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (src[1:] + src[:-1]) * np.diff(res.tau))])
    return float(np.max(np.abs(mass - cum)))


def l2_rel_error(res: SolverResult, Da: float, tau_min: float = 0.0) -> float:
    mask = res.tau > tau_min
    ref = exact_solution(res.xi, res.tau[mask], Da)
    return float(np.linalg.norm(res.u[mask] - ref) / np.linalg.norm(ref))


def penetration_depth(xi: np.ndarray, u: np.ndarray, level: float = 0.1) -> float:
    """Smallest ξ where u falls below ``level`` (1.0 if it never does)."""
    below = np.where(u < level)[0]
    if below.size == 0:
        return 1.0
    i = below[0]
    if i == 0:
        return 0.0
    return float(xi[i - 1] + (level - u[i - 1]) * (xi[i] - xi[i - 1]) / (u[i] - u[i - 1]))
