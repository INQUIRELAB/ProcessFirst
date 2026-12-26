import numpy as np
import pytest

from synthesis_planner.physics.diffusion.reaction_diffusion import (RDProblem, exact_solution, l2_rel_error,
                                                                    solve_mol, steady_state, steady_state_mass)
from synthesis_planner.physics.kinetics.solid_state import (TemperatureProgram, reaction_progress,
                                                            reaction_progress_ode)


def test_exact_solution_boundary_and_steady_limit():
    xi = np.linspace(0, 1, 101)
    u = exact_solution(xi, np.array([50.0]), 10.0)[0]
    assert u[0] == pytest.approx(1.0, abs=1e-6)
    assert np.max(np.abs(u - steady_state(xi, 10.0))) < 1e-6


def test_steady_state_mass_and_truncation_control():
    for Da in (1.0, 10.0, 100.0):
        # Verify M_ss against fine numerical integration of u_ss
        xi = np.linspace(0, 1, 10001)
        us = steady_state(xi, Da)
        num_mass = np.trapezoid(us, xi)
        ana_mass = steady_state_mass(Da)
        assert abs(num_mass - ana_mass) < 1e-6

        # Verify series convergence: N=400 vs N=800 terms at tau=0.01
        xi_test = np.linspace(0, 1, 101)
        u_400 = exact_solution(xi_test, np.array([0.01]), Da, n_terms=400)[0]
        u_800 = exact_solution(xi_test, np.array([0.01]), Da, n_terms=800)[0]
        assert np.max(np.abs(u_400 - u_800)) < 1e-12


def test_mol_solver_accuracy():
    res = solve_mol(RDProblem(10.0, 1.0), nx=200, save_every=0.05)
    assert l2_rel_error(res, 10.0, tau_min=0.05) < 1e-3


@pytest.mark.parametrize("model", ["D1", "D3", "D4"])
def test_kinetics_integral_matches_ode(model):
    prog = TemperatureProgram.isothermal_with_ramp(1173.15, 5 * 3600, 5 / 60)
    r = reaction_progress(model, prog, 1e-6, 2.0e5, 5e-6)
    assert r.status == "ok"
    t_all, a_int = np.array(r.times_s), np.array(r.alpha)
    t0, _ = reaction_progress_ode(model, prog, 1e-6, 2.0e5, 5e-6)
    mask = t_all >= t0[0]
    ts, a = reaction_progress_ode(model, prog, 1e-6, 2.0e5, 5e-6, t_eval=t_all[mask])
    assert np.max(np.abs(a_int[mask] - a)) < 1e-4


def test_kinetics_refuses_missing_parameters():
    prog = TemperatureProgram([(0.0, 1000.0), (3600.0, 1000.0)])
    assert reaction_progress("D3", prog, None, 2e5, 1e-6).status == "missing_parameters"
