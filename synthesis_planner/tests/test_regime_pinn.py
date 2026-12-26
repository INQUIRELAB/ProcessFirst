"""Mathematical and structural tests for the regime-specialized reaction–diffusion PINNs."""

import math
import numpy as np
import pytest
import torch

from synthesis_planner.physics.pinn.rd_pinn import ReactionDiffusionPINN
from synthesis_planner.physics.pinn.regime_pinn import (
    REGIMES,
    RegimeSpecializedPINN,
    get_regime_config,
)


def test_regime_definitions_and_bounds():
    assert "L" in REGIMES and "M" in REGIMES and "H" in REGIMES
    assert REGIMES["L"]["da_min"] == 1.0 and REGIMES["L"]["da_max"] == 10.0
    assert REGIMES["M"]["da_min"] == 10.0 and abs(REGIMES["M"]["da_max"] - 30.0) < 1e-6
    assert abs(REGIMES["H"]["da_min"] - 30.0) < 1e-6 and REGIMES["H"]["da_max"] == 100.0

    # Log bounds must be contiguous
    assert REGIMES["L"]["log10_da_max"] == REGIMES["M"]["log10_da_min"]
    assert REGIMES["M"]["log10_da_max"] == REGIMES["H"]["log10_da_min"]
    assert REGIMES["L"]["log10_da_min"] == 0.0
    assert REGIMES["H"]["log10_da_max"] == 2.0


@pytest.mark.parametrize("regime,da_min,da_max", [
    ("L", 1.0, 10.0),
    ("M", 10.0, 30.0),
    ("H", 30.0, 100.0),
])
def test_regime_normalization(regime, da_min, da_max):
    cfg = get_regime_config(regime, seed=1234)
    model = ReactionDiffusionPINN(cfg)

    # Check that da_min maps to s = -1 and da_max maps to s = +1
    eta = torch.tensor([[0.5]], dtype=torch.float32)
    tau = torch.tensor([[0.5]], dtype=torch.float32)

    z_min = model._normalise(eta, tau, torch.tensor([[math.log10(da_min)]], dtype=torch.float32))
    assert abs(z_min[0, 2].item() - (-1.0)) < 1e-5

    z_max = model._normalise(eta, tau, torch.tensor([[math.log10(da_max)]], dtype=torch.float32))
    assert abs(z_max[0, 2].item() - (1.0)) < 1e-5

    # Check midpoint maps near 0
    mid_log = 0.5 * (math.log10(da_min) + math.log10(da_max))
    z_mid = model._normalise(eta, tau, torch.tensor([[mid_log]], dtype=torch.float32))
    assert abs(z_mid[0, 2].item()) < 1e-5


@pytest.mark.parametrize("regime", ["L", "M", "H"])
def test_regime_exact_boundary_enforcement(regime):
    cfg = get_regime_config(regime, seed=42)
    model = ReactionDiffusionPINN(cfg)
    meta = REGIMES[regime]
    da_test = 0.5 * (meta["da_min"] + meta["da_max"])
    log_da = torch.tensor([[math.log10(da_test)]], dtype=torch.float32)

    # Dirichlet at xi=0: u(0, tau) == 1.0
    taus = torch.linspace(0.01, 1.0, 20).unsqueeze(1)
    zeros = torch.zeros_like(taus)
    log_das = torch.full_like(taus, math.log10(da_test))
    u_dirichlet = model.u(zeros, taus, log_das)
    assert torch.allclose(u_dirichlet, torch.ones_like(u_dirichlet), atol=1e-6)

    # Neumann at xi=1: u_xi(1, tau) == 0.0
    r_neumann = model.neumann_residual(taus, log_das)
    assert torch.allclose(r_neumann, torch.zeros_like(r_neumann), atol=1e-6)

    # IC at tau=0: u(xi, 0) == 0.0 for xi > 0
    xis = torch.linspace(0.05, 1.0, 20).unsqueeze(1)
    zeros_tau = torch.zeros_like(xis)
    log_das_ic = torch.full_like(xis, math.log10(da_test))
    u_ic = model.u(xis, zeros_tau, log_das_ic)
    assert torch.allclose(u_ic, torch.zeros_like(u_ic), atol=1e-6)


@pytest.mark.parametrize("regime", ["L", "M", "H"])
def test_regime_autograd_flux_consistency(regime):
    cfg = get_regime_config(regime, seed=1234)
    model = ReactionDiffusionPINN(cfg)
    meta = REGIMES[regime]
    da_val = 0.5 * (meta["da_min"] + meta["da_max"])
    tau = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float32)
    log_da = torch.full_like(tau, math.log10(da_val))

    flux = model.flux_in(tau, log_da)
    assert flux.shape == (3, 1)
    assert torch.all(torch.isfinite(flux))


def test_coordinator_routing():
    models = {
        "L": ReactionDiffusionPINN(get_regime_config("L")),
        "M": ReactionDiffusionPINN(get_regime_config("M")),
        "H": ReactionDiffusionPINN(get_regime_config("H")),
    }
    coord = RegimeSpecializedPINN(models)

    assert coord.route(1.0) == "L"
    assert coord.route(5.0) == "L"
    assert coord.route(9.99) == "L"
    assert coord.route(10.0) == "M"
    assert coord.route(20.0) == "M"
    assert coord.route(30.0) == "M"
    assert coord.route(30.01) == "H"
    assert coord.route(100.0) == "H"

    # Test boundary models getter
    reg_a, reg_b, m_a, m_b = coord.get_models_at_boundary(10.0)
    assert reg_a == "L" and reg_b == "M"
    assert m_a is models["L"] and m_b is models["M"]

    reg_a, reg_b, m_a, m_b = coord.get_models_at_boundary(30.0)
    assert reg_a == "M" and reg_b == "H"
    assert m_a is models["M"] and m_b is models["H"]

    with pytest.raises(ValueError):
        coord.get_models_at_boundary(20.0)

