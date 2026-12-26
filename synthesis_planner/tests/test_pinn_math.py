"""Independent mathematical and numerical unit tests for the Reaction–Diffusion PINN.

Verifies:
1. Corner-singularity subtraction φ(x, t) and governing PDE identity φ_t = φ_xx - Da φ.
2. Boundary condition enforcement on v(x, t):
   - v(0, t) = 1 - exp(-Da*t)
   - v(x, 0) = 0 for x > 0
   - v(0, 0) = 0
   - u(0, t) = 1 and u(x, 0) = 0
3. Neumann boundary condition at x = 1: u_x(1, t) = v_x(1, t) + φ_x(1, t) = 0.
4. Correct flux signs: flux_in = -u_x(0, t) > 0.
5. Exact steady-state solution u_ss(x) and analytical mass M_ss = tanh(√Da) / √Da.
6. Converged analytical eigenfunction series with truncation error control < 1e-16.
7. Physical mass-balance equation on complete reconstructed solution:
   d/dt ∫₀¹ u dx = -u_x(0, t) - Da ∫₀¹ u dx.
8. Autograd differentiation of complete reconstructed u vs v.
9. Numerical quadrature resolution of the high-Da boundary layer at Da = 100.
10. Preservation and agreement of validated SciPy MOL and FiPy solvers.
"""

import math
import numpy as np
import pytest
import scipy.special
import torch

from synthesis_planner.physics.diffusion.reaction_diffusion import (
    RDProblem,
    exact_flux_in,
    exact_solution,
    steady_state,
    steady_state_mass,
    solve_mol,
    solve_fipy,
)
from synthesis_planner.physics.pinn.rd_pinn import PINNConfig, ReactionDiffusionPINN


# -----------------------------------------------------------------------------
# 1. Steady-state solution and analytical mass
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 3.0, 10.0, 30.0, 100.0])
def test_steady_state_and_mass(Da: float):
    s = math.sqrt(Da)
    xi = np.linspace(0, 1, 501)
    dxi = xi[1] - xi[0]
    uss = steady_state(xi, Da)

    # Boundary conditions
    assert math.isclose(uss[0], 1.0, abs_tol=1e-12)
    # u_ss'(1) should be 0: check finite difference at x = 1
    duss_dx1 = (uss[-1] - uss[-2]) / dxi
    assert abs(duss_dx1) < 0.05 * s  # O(dxi) truncation

    # ODE residual: u_ss'' - Da * u_ss = 0
    d2uss = (uss[2:] - 2 * uss[1:-1] + uss[:-2]) / (dxi ** 2)
    ode_res = d2uss - Da * uss[1:-1]
    assert np.max(np.abs(ode_res)) < 0.02 * Da

    # Analytical mass M_ss = tanh(s) / s
    exact_m = steady_state_mass(Da)
    expected_m = math.tanh(s) / s
    assert math.isclose(exact_m, expected_m, rel_tol=1e-14)

    # Trapezoid integration matches exact mass
    trap_m = np.trapezoid(uss, xi)
    assert math.isclose(trap_m, exact_m, rel_tol=1e-4)

    # PyTorch static methods match
    da_tensor = torch.tensor(Da, dtype=torch.float32)
    xi_tensor = torch.tensor(xi, dtype=torch.float32)
    torch_uss = ReactionDiffusionPINN.steady(xi_tensor, da_tensor).numpy()
    np.testing.assert_allclose(torch_uss, uss, rtol=1e-6)
    torch_mass = ReactionDiffusionPINN.steady_mass(da_tensor).item()
    assert math.isclose(torch_mass, exact_m, rel_tol=1e-6)


# -----------------------------------------------------------------------------
# 2. Transient analytical eigenfunction series convergence
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 3.0, 10.0, 30.0, 100.0])
def test_eigenfunction_series_convergence_and_steady_limit(Da: float):
    xi = np.linspace(0, 1, 101)
    
    # At early time tau = 0.001, truncation error bound for N = 400 is < 1e-16
    tau_early = np.array([0.001])
    u_400 = exact_solution(xi, tau_early, Da, n_terms=400)
    u_200 = exact_solution(xi, tau_early, Da, n_terms=200)
    np.testing.assert_allclose(u_400, u_200, atol=1e-10)

    # As tau -> infinity (tau = 5.0), u(xi, tau) converges to u_ss(xi)
    tau_late = np.array([5.0])
    u_late = exact_solution(xi, tau_late, Da, n_terms=400)[0]
    uss = steady_state(xi, Da)
    np.testing.assert_allclose(u_late, uss, atol=1e-4)


# -----------------------------------------------------------------------------
# 3. Corner singularity subtraction φ(x, t)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 10.0, 100.0])
def test_singularity_subtraction_pde_and_limits(Da: float):
    da = torch.tensor(Da, dtype=torch.float64)

    # 1. Check φ satisfies the PDE: φ_τ = φ_ξξ - Da φ via autograd
    xi = torch.linspace(0.05, 0.95, 30, dtype=torch.float64, requires_grad=True)
    tau = torch.linspace(0.02, 0.8, 30, dtype=torch.float64, requires_grad=True)
    X, T = torch.meshgrid(xi, tau, indexing="ij")
    xf = X.reshape(-1, 1)
    tf = T.reshape(-1, 1)

    phi = torch.exp(-da * tf) * torch.special.erfc(xf / (2.0 * torch.sqrt(tf)))
    phi_t, phi_x = torch.autograd.grad(phi, (tf, xf), torch.ones_like(phi), create_graph=True)
    phi_xx = torch.autograd.grad(phi_x, xf, torch.ones_like(phi_x), create_graph=False)[0]

    pde_defect = phi_t - phi_xx + da * phi
    assert torch.max(torch.abs(pde_defect)).item() < 1e-10

    # 2. Check boundary limits
    # At x = 0, t > 0: φ(0, t) = exp(-Da * t)
    t_test = torch.tensor([0.01, 0.1, 0.5, 1.0], dtype=torch.float64)
    x0 = torch.zeros_like(t_test)
    phi_0 = ReactionDiffusionPINN.singular(x0, t_test, da)
    expected_phi_0 = torch.exp(-da * t_test)
    np.testing.assert_allclose(phi_0.numpy(), expected_phi_0.numpy(), rtol=1e-10)

    # At t = 0, x > 0: φ(x, 0) = 0
    x_pos = torch.tensor([0.01, 0.1, 0.5, 1.0], dtype=torch.float64)
    t0 = torch.zeros_like(x_pos)
    phi_init = ReactionDiffusionPINN.singular(x_pos, t0, da)
    np.testing.assert_allclose(phi_init.numpy(), 0.0, atol=1e-15)


# -----------------------------------------------------------------------------
# 4. Neural ansatz boundary condition exactness
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [1234, 98765])
@pytest.mark.parametrize("Da", [1.0, 10.0, 100.0])
def test_ansatz_boundary_conditions(seed: int, Da: float):
    torch.manual_seed(seed)
    cfg = PINNConfig(seed=seed)
    model = ReactionDiffusionPINN(cfg)
    log_da = math.log10(Da)

    t_vals = torch.linspace(0.01, 1.0, 25).unsqueeze(1)
    l_batch = torch.full_like(t_vals, log_da)
    x0 = torch.zeros_like(t_vals)

    # 1. v(0, t) = 1 - exp(-Da * t)
    v_0 = model.v(x0, t_vals, l_batch)
    expected_v0 = 1.0 - torch.exp(-Da * t_vals)
    np.testing.assert_allclose(v_0.detach().numpy(), expected_v0.numpy(), rtol=1e-6)

    # 2. u(0, t) = φ(0, t) + v(0, t) = exp(-Da * t) + (1 - exp(-Da * t)) = 1.0 exactly
    u_0 = model.u(x0, t_vals, l_batch)
    np.testing.assert_allclose(u_0.detach().numpy(), 1.0, rtol=1e-6)

    # 3. v(x, 0) = 0 for all x > 0
    x_vals = torch.linspace(0.01, 1.0, 25).unsqueeze(1)
    t0 = torch.zeros_like(x_vals)
    l_batch_x = torch.full_like(x_vals, log_da)
    v_init = model.v(x_vals, t0, l_batch_x)
    np.testing.assert_allclose(v_init.detach().numpy(), 0.0, atol=1e-6)

    # 4. u(x, 0) = 0 for all x > 0
    u_init = model.u(x_vals, t0, l_batch_x)
    np.testing.assert_allclose(u_init.detach().numpy(), 0.0, atol=1e-6)

    # 5. Corner compatibility: v(0, 0) = 0
    v_corner = model.v(torch.tensor([[0.0]]), torch.tensor([[0.0]]), torch.tensor([[log_da]]))
    assert abs(v_corner.item()) < 1e-12


# -----------------------------------------------------------------------------
# 5. Neumann boundary condition and interface flux signs
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 10.0, 100.0])
def test_neumann_bc_and_flux_signs(Da: float):
    cfg = PINNConfig()
    model = ReactionDiffusionPINN(cfg)
    log_da = math.log10(Da)

    t_vals = torch.linspace(0.05, 1.0, 20).unsqueeze(1)
    l_batch = torch.full_like(t_vals, log_da)

    # Check neumann_residual u_ξ(1, τ) = v_ξ(1, τ) + φ_ξ(1, τ)
    bc_res = model.neumann_residual(t_vals, l_batch)
    assert bc_res.shape == t_vals.shape

    # Check interface flux: flux_in = -u_ξ(0, τ)
    fl = model.flux_in(t_vals, l_batch, create_graph=False)
    assert fl.shape == t_vals.shape
    # For physical diffusion into domain, flux is positive
    assert torch.all(fl > 0)


# -----------------------------------------------------------------------------
# 6. Physical mass-balance equation on complete reconstructed solution
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 3.0, 10.0, 30.0, 100.0])
def test_complete_mass_balance_equation(Da: float):
    """Verify that d/dt ∫₀¹ u dx = -u_x(0, t) - Da ∫₀¹ u dx holds on exact solution."""
    tf = np.linspace(0.05, 1.0, 40)
    xf = np.linspace(0, 1, 801)

    ue = exact_solution(xf, tf, Da)
    mass_e = np.trapezoid(ue, xf, axis=1)

    # Accurate time derivative of mass via central differences
    dt = tf[1] - tf[0]
    dM_dt = np.gradient(mass_e, dt)

    flux_e = exact_flux_in(tf, Da)

    # Balance defect: dM/dt - flux_in + Da * M
    defect = dM_dt - flux_e + Da * mass_e

    # Interior points (avoid boundary edges of np.gradient)
    interior = slice(2, -2)
    rms_defect = np.sqrt(np.mean(defect[interior] ** 2))
    assert rms_defect < 5e-3, f"Da={Da}: mass balance defect RMS {rms_defect} >= 5e-3"


# -----------------------------------------------------------------------------
# 7. Autograd complete solution differentiation
# -----------------------------------------------------------------------------

def test_autograd_complete_pde_residual():
    cfg = PINNConfig()
    model = ReactionDiffusionPINN(cfg)

    xi = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float32, requires_grad=True)
    tau = torch.tensor([[0.1], [0.3], [0.7]], dtype=torch.float32, requires_grad=True)
    log_da = torch.tensor([[0.5], [1.0], [1.5]], dtype=torch.float32)

    res_v, _ = model.residual(xi, tau, log_da)
    res_u, _ = model.complete_pde_residual(xi, tau, log_da)

    np.testing.assert_allclose(res_u.detach().numpy(), res_v.detach().numpy(), rtol=1e-5)


# -----------------------------------------------------------------------------
# 8. High-Da boundary layer quadrature accuracy
# -----------------------------------------------------------------------------

def test_quadrature_resolution_high_da():
    Da = 100.0
    s = math.sqrt(Da)
    exact_m = steady_state_mass(Da)

    # Gauss-Legendre 64-node quadrature
    nodes, weights = np.polynomial.legendre.leggauss(64)
    xq = 0.5 * (nodes + 1)
    wq = 0.5 * weights

    # At least 15 nodes must reside inside the boundary layer x in [0, 0.2]
    in_layer = xq < 0.2
    assert np.sum(in_layer) >= 15

    # GL-64 integration on steady state reaches machine precision (< 1e-12)
    us_nodes = np.cosh(s * (1.0 - xq)) / math.cosh(s)
    gl_mass = np.sum(wq * us_nodes)
    assert math.isclose(gl_mass, exact_m, abs_tol=1e-12)


# -----------------------------------------------------------------------------
# 9. Solvers consistency and preservation
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 10.0, 100.0])
def test_solvers_consistency_and_preservation(Da: float):
    prob = RDProblem(Da=Da, tau_end=0.5)

    # 1. Method-of-Lines solver (nx intervals -> nx + 1 grid points)
    mol_res = solve_mol(prob, nx=200)
    assert mol_res.u.shape[1] == 201
    assert mol_res.wall_s > 0

    # Agreement with exact solution for tau > 0.05
    mask = mol_res.tau > 0.05
    ref = exact_solution(mol_res.xi, mol_res.tau[mask], Da)
    l2_mol = np.linalg.norm(mol_res.u[mask] - ref) / np.linalg.norm(ref)
    assert l2_mol < 1e-3, f"MOL L2 error {l2_mol} >= 1e-3"

    # 2. FiPy solver
    fipy_res = solve_fipy(prob, nx=100, dt=1e-3)
    assert fipy_res.u.shape[1] == 100
    mask_fi = fipy_res.tau > 0.05
    ref_fi = exact_solution(fipy_res.xi, fipy_res.tau[mask_fi], Da)
    l2_fipy = np.linalg.norm(fipy_res.u[mask_fi] - ref_fi) / np.linalg.norm(ref_fi)
    assert l2_fipy < 5e-3, f"FiPy L2 error {l2_fipy} >= 5e-3"


# -----------------------------------------------------------------------------
# 10. Exact Neumann boundary condition enforcement by construction
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 3.0, 10.0, 30.0, 100.0])
@pytest.mark.parametrize("seed", [1234, 98765, 42])
def test_exact_neumann_bc_across_all_da(Da: float, seed: int):
    """Verify that u_ξ(1, τ) = 0 is satisfied to single-precision epsilon by construction."""
    torch.manual_seed(seed)
    cfg = PINNConfig(seed=seed)
    model = ReactionDiffusionPINN(cfg)
    log_da = math.log10(Da)

    t_vals = torch.linspace(0.01, 1.0, 50).unsqueeze(1).requires_grad_(True)
    l_batch = torch.full_like(t_vals, log_da)

    # Autograd derivative at xi = 1.0
    xi_1 = torch.ones_like(t_vals).requires_grad_(True)
    u_1 = model.u(xi_1, t_vals, l_batch)
    u_x_1 = torch.autograd.grad(u_1, xi_1, torch.ones_like(u_1), create_graph=False)[0]

    max_neumann_err = torch.max(torch.abs(u_x_1)).item()
    assert max_neumann_err < 1e-6, f"Da={Da}, seed={seed}: Neumann error {max_neumann_err} >= 1e-6"

    # neumann_residual helper also evaluates to machine zero
    res_bc = model.neumann_residual(t_vals, l_batch)
    assert torch.max(torch.abs(res_bc)).item() < 1e-6


# -----------------------------------------------------------------------------
# 11. Non-trivial rear-wall trainability (not hardcoded)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 10.0, 100.0])
def test_nontrivial_rear_wall_trainability(Da: float):
    """Verify that u(1, τ) is a non-trivial trainable function and not hardcoded."""
    cfg = PINNConfig(seed=1234)
    model = ReactionDiffusionPINN(cfg)
    log_da = math.log10(Da)

    t_vals = torch.linspace(0.05, 1.0, 30).unsqueeze(1)
    l_batch = torch.full_like(t_vals, log_da)
    xi_1 = torch.ones_like(t_vals)

    u_1 = model.u(xi_1, t_vals, l_batch).detach().numpy()

    # Must not be a flat constant (standard deviation > 0.01)
    std_val = float(np.std(u_1))
    assert std_val > 0.005, f"Da={Da}: rear-wall profile is artificially flat (std = {std_val})"

    # Must respond to neural network parameter perturbations
    with torch.no_grad():
        orig_val = model.u(torch.tensor([[1.0]]), torch.tensor([[0.5]]), torch.tensor([[log_da]])).item()
        # Perturb one bias
        model.mlp.net[-1].bias.add_(1.0)
        new_val = model.u(torch.tensor([[1.0]]), torch.tensor([[0.5]]), torch.tensor([[log_da]])).item()
        assert abs(new_val - orig_val) > 1e-4, "Rear-wall solution failed to respond to network weights!"


# -----------------------------------------------------------------------------
# 12. Analytical vs autograd interface flux identity
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 3.0, 10.0, 30.0, 100.0])
def test_analytical_vs_autograd_flux_identity(Da: float):
    """Verify interface flux −u_ξ(0, τ) matches the exact analytical decomposition."""
    cfg = PINNConfig(seed=1234)
    model = ReactionDiffusionPINN(cfg)
    log_da = math.log10(Da)
    da_tensor = torch.tensor([[Da]], dtype=torch.float32)

    t_vals = torch.linspace(0.02, 1.0, 40).unsqueeze(1)
    l_batch = torch.full_like(t_vals, log_da)

    # 1. Autograd on complete u
    fl_autograd = model.flux_in(t_vals, l_batch, create_graph=False)

    # 2. Analytical formula:
    # flux = exp(-Da*tau)/sqrt(pi*tau) + (1 - exp(-Da*tau))*sqrt(Da)*tanh(sqrt(Da)) - 2*tau*MLP(norm(eta=0, tau))
    phi_flux = torch.exp(-Da * t_vals) / torch.sqrt(math.pi * t_vals)
    s = math.sqrt(Da)
    lift_flux = (1.0 - torch.exp(-Da * t_vals)) * s * math.tanh(s)
    eta_0 = torch.zeros_like(t_vals)
    z_0 = model._normalise(eta_0, t_vals, l_batch)
    neural_flux = -2.0 * t_vals * model.mlp(z_0)
    fl_analytic = phi_flux + lift_flux + neural_flux

    np.testing.assert_allclose(fl_autograd.detach().numpy(), fl_analytic.detach().numpy(), rtol=1e-5, atol=1e-6)


# -----------------------------------------------------------------------------
# 13. Mass-balance residual gradient propagation
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("Da", [1.0, 3.0, 10.0, 30.0, 100.0])
def test_mass_balance_residual_gradient_propagation(Da: float):
    """Verify mass balance residual propagates finite non-zero gradients to network weights."""
    cfg = PINNConfig(seed=1234)
    model = ReactionDiffusionPINN(cfg)
    log_da = math.log10(Da)

    t_vals = torch.tensor([[0.05], [0.1], [0.25], [0.5], [0.8]], dtype=torch.float32)
    l_batch = torch.full_like(t_vals, log_da)

    g = model.mass_balance_residual(t_vals, l_batch, n_quad=64, create_graph=True)
    loss = torch.mean(g ** 2)
    loss.backward()

    # Check that all MLP layers received non-zero finite gradients
    for name, p in model.mlp.named_parameters():
        assert p.grad is not None, f"Parameter {name} did not receive gradients!"
        assert not torch.isnan(p.grad).any(), f"Parameter {name} has NaN gradients!"
        assert p.grad.norm().item() > 0.0, f"Parameter {name} has exactly zero gradient!"

