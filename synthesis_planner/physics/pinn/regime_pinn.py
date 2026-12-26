"""Regime-specialized Reaction–Diffusion Physics-Informed Neural Networks.

Option B: Three independent neural networks, each trained over a restricted Damköhler domain:
- PINN-L: Da ∈ [1, 10]    (log10 Da ∈ [0.0, 1.0])
- PINN-M: Da ∈ [10, 30]   (log10 Da ∈ [1.0, log10(30)])
- PINN-H: Da ∈ [30, 100]  (log10 Da ∈ [log10(30), 2.0])

Each model reuses the exact boundary-constrained v6 architecture:
- Analytical corner-singularity subtraction φ(ξ, τ) = e^{−Da τ} erfc(ξ / (2√τ)).
- Exact Dirichlet boundary enforcement u(0, τ) ≡ 1.0.
- Exact Neumann boundary enforcement u_ξ(1, τ) ≡ 0.0.
- Exact initial-condition enforcement u(ξ, 0) ≡ 0.0.
- Direct autograd interface flux −u_ξ(0, τ).
- Interior PDE residual and global mass-balance losses (λ_bc = 0.0, λ_balance = 0.5).

Each network has its own parameters, optimizer, training state, and checkpoint.
Damköhler number Da is normalized within each regime's bounds to [-1, 1] for neural inputs,
while retaining its exact physical value in the governing PDE and base solution lift.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from synthesis_planner.physics.pinn.rd_pinn import (
    PINNConfig,
    ReactionDiffusionPINN,
    load,
    predict_field,
    train,
)

REGIMES = {
    "L": {
        "name": "PINN-L",
        "da_min": 1.0,
        "da_max": 10.0,
        "log10_da_min": 0.0,
        "log10_da_max": 1.0,
        "benchmark_da": [1.0, 3.0, 10.0],
        "intermediate_da": [2.0, 5.0, 7.0],
    },
    "M": {
        "name": "PINN-M",
        "da_min": 10.0,
        "da_max": 30.0,
        "log10_da_min": 1.0,
        "log10_da_max": math.log10(30.0),
        "benchmark_da": [10.0, 30.0],
        "intermediate_da": [15.0, 20.0, 25.0],
    },
    "H": {
        "name": "PINN-H",
        "da_min": 30.0,
        "da_max": 100.0,
        "log10_da_min": math.log10(30.0),
        "log10_da_max": 2.0,
        "benchmark_da": [30.0, 100.0],
        "intermediate_da": [40.0, 50.0, 70.0],
    },
}


def get_regime_config(regime: str, seed: int = 1234) -> PINNConfig:
    """Return the frozen v6 PINNConfig customized for the given regime and seed."""
    reg = regime.upper()
    if reg not in REGIMES:
        raise ValueError(f"Unknown regime '{regime}'. Expected one of {list(REGIMES.keys())}.")
    meta = REGIMES[reg]
    return PINNConfig(
        log10_da_min=meta["log10_da_min"],
        log10_da_max=meta["log10_da_max"],
        tau_end=1.0,
        width=128,
        depth=5,
        n_collocation=8192,
        n_bc=2048,
        lambda_bc=0.0,
        residual_weight_power=1.0,
        adam_iters=20000,
        adam_lr=1e-3,
        lbfgs_iters=1500,
        seed=seed,
        lambda_balance=0.5,
        n_balance=512,
        n_quad=64,
    )


class RegimeSpecializedPINN:
    """Composite coordinator managing three independent regime-specialized PINNs."""

    def __init__(self, models: dict[str, ReactionDiffusionPINN]):
        for reg in ("L", "M", "H"):
            if reg not in models:
                raise ValueError(f"Missing model for regime '{reg}'. Provided: {list(models.keys())}")
        self.models = models

    @staticmethod
    def route(Da: float) -> str:
        """Route a given Damköhler number to the appropriate specialized regime model."""
        if Da < 10.0:
            return "L"
        elif Da <= 30.0:
            return "M"
        else:
            return "H"

    def predict_field(self, xi: np.ndarray, tau: np.ndarray, Da: float) -> np.ndarray:
        """Evaluate concentration field u(ξ, τ) using the regime-specialized model."""
        reg = self.route(Da)
        return predict_field(self.models[reg], xi, tau, Da)

    def flux_in(self, tau: torch.Tensor, Da: float, create_graph: bool = False) -> torch.Tensor:
        """Evaluate interface flux −u_ξ(0, τ) using the regime-specialized model."""
        reg = self.route(Da)
        log_da = torch.full_like(tau, math.log10(Da))
        return self.models[reg].flux_in(tau, log_da, create_graph=create_graph)

    def get_models_at_boundary(self, boundary_da: float) -> tuple[str, str, ReactionDiffusionPINN, ReactionDiffusionPINN]:
        """Return the two adjacent models meeting at a regime boundary (Da=10 or Da=30)."""
        if abs(boundary_da - 10.0) < 1e-5:
            return "L", "M", self.models["L"], self.models["M"]
        elif abs(boundary_da - 30.0) < 1e-5:
            return "M", "H", self.models["M"], self.models["H"]
        else:
            raise ValueError(f"Da={boundary_da} is not an internal regime boundary. Expected 10.0 or 30.0.")


def load_regime_ensemble(base_checkpoint_dir: Path, seed: int = 1234) -> RegimeSpecializedPINN:
    """Load the three regime models from disk for a specific seed."""
    models = {}
    for reg in ("L", "M", "H"):
        ck_path = base_checkpoint_dir / f"regime_{reg}" / f"seed_{seed}" / "rd_pinn.pt"
        if not ck_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for regime {reg}, seed {seed}: {ck_path}")
        models[reg] = load(ck_path)
    return RegimeSpecializedPINN(models)

