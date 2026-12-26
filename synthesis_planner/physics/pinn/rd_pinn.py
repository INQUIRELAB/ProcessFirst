"""Parametric physics-informed neural network for the 1-D reaction–diffusion problem.

Same problem as ``physics.diffusion.reaction_diffusion`` (non-dimensional):
    u_τ = u_ξξ − Da u,  u(0,τ)=1, u_ξ(1,τ)=0, u(ξ,0)=0,   Da ∈ [Da_min, Da_max].

Formulation (singularity subtraction & exact boundary constraint)
-----------------------------------------------------------------
The data are incompatible at the corner (u jumps 0→1 at ξ=0, τ=0), which a smooth network
cannot represent. We subtract the exact singular part
    φ(ξ,τ) = e^{−Da τ} erfc(ξ / (2√τ)),
which satisfies φ_τ = φ_ξξ − Da φ exactly, φ(ξ,0)=0 (ξ>0). The remainder v = u − φ solves the
same PDE with smooth, compatible data:
    v(0,τ) = 1 − e^{−Da τ},  v(ξ,0) = 0,  v_ξ(1,τ) = −φ_ξ(1,τ) = e^{−Da τ} e^{−1/(4τ)} / √(πτ).
All boundary and initial conditions are satisfied EXACTLY by construction:
    v(ξ, τ) = v_0(ξ, τ) + v_neural(ξ, τ)
where:
    v_0(ξ, τ) = (1 − e^{−Da τ}) u_s(ξ) + ½ ξ² [−φ_ξ(1, τ)]
    v_neural(ξ, τ) = τ η(ξ) N_θ(η(ξ), τ, log10 Da),  with η(ξ) = ξ(2 − ξ).
Because η(0) = 0, η'(1) = 0, and h(0) = 0, h'(1) = 1:
- Dirichlet: u(0, τ) = 1 (identically)
- Neumann: u_ξ(1, τ) = 0 (identically)
- Initial: u(ξ, 0) = 0 for ξ > 0 (identically)
- Non-trivial remainder: u(1, τ) = φ(1, τ) + v_0(1, τ) + τ N_θ(1, τ, log10 Da) is fully trainable.

Loss
----
    L = ⟨(r / (1+Da)^p)²⟩_Ω + λ_bc ⟨(u_ξ(1,τ))²⟩,   r = v_τ − v_ξξ + Da v  (autograd)
Since u_ξ(1,τ) = 0 is satisfied identically by construction, the boundary residual is machine-zero,
eliminating the Pareto trade-off between the boundary condition and the PDE residual.

Mass balance law (conservative PINN)
------------------------------------
Integrating the PDE over ξ gives the exact balance law for M(τ) = ∫₀¹ u dξ:
    dM/dτ = −u_ξ(0,τ) − Da M(τ)   (assuming impermeable back face u_ξ(1,τ) = 0).
The balance defect on the complete reconstructed solution u = φ + v is:
    g(τ) = dM/dτ − flux_in(τ) + Da M(τ) = dM/dτ + u_ξ(0,τ) + Da M(τ).
Interface flux flux_in(τ) = −u_ξ(0,τ) is evaluated by differentiating the complete reconstructed
solution u(0,τ) directly via autograd (with create_graph=True), ensuring full gradient propagation
to the neural network parameters while avoiding formula mismatch.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from synthesis_planner.hardware import require_cuda


@dataclass
class PINNConfig:
    log10_da_min: float = 0.0
    log10_da_max: float = 2.0
    tau_end: float = 1.0
    width: int = 128
    depth: int = 5
    n_collocation: int = 8192
    n_bc: int = 2048
    lambda_bc: float = 1.0
    residual_weight_power: float = 1.0  # residual scaled by (1+Da)^-p
    adam_iters: int = 20000
    adam_lr: float = 1e-3
    lbfgs_iters: int = 1500
    seed: int = 1234
    lambda_balance: float = 0.0  # weight of the global balance-law residual (0 disables)
    n_balance: int = 256         # (τ, Da) pairs per step for the balance term
    n_quad: int = 64             # Gauss-Legendre nodes in ξ


class MLP(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.net(z)


class ReactionDiffusionPINN(nn.Module):
    def __init__(self, cfg: PINNConfig):
        super().__init__()
        self.cfg = cfg
        self.mlp = MLP(cfg.width, cfg.depth)

    def _normalise(self, eta, tau, log_da):
        c = self.cfg
        s = 2 * (log_da - c.log10_da_min) / (c.log10_da_max - c.log10_da_min) - 1
        return torch.cat([2 * eta - 1, 2 * tau / c.tau_end - 1, s], dim=1)

    @staticmethod
    def steady(xi, da):
        s = torch.sqrt(da)
        return torch.cosh(s * (1 - xi)) / torch.cosh(s)

    @staticmethod
    def steady_mass(da):
        """Analytical integrated mass at steady state: M_ss = tanh(√Da) / √Da."""
        s = torch.sqrt(da)
        return torch.tanh(s) / s

    @staticmethod
    def singular(xi, tau, da):
        """φ = e^{−Da τ} erfc(ξ/(2√τ)); φ(ξ>0, 0) = 0, φ(0, 0⁺) = 1."""
        safe_tau = torch.clamp(tau, min=1e-30)
        val = torch.exp(-da * tau) * torch.special.erfc(xi / (2 * torch.sqrt(safe_tau)))
        return torch.where(tau > 0, val, torch.where(xi > 0, torch.zeros_like(val), torch.ones_like(val)))

    @staticmethod
    def singular_dxi(xi, tau, da):
        safe_tau = torch.clamp(tau, min=1e-12)
        val = -torch.exp(-da * tau) * torch.exp(-xi ** 2 / (4 * safe_tau)) / torch.sqrt(math.pi * safe_tau)
        # For xi > 0 at tau <= 0, the exact mathematical limit is 0
        return torch.where((tau <= 0) & (xi > 0), torch.zeros_like(val), val)

    def v0(self, xi, tau, da):
        """Boundary-conforming base solution satisfying Dirichlet at ξ=0, Neumann at ξ=1, and IC at τ=0."""
        b = -self.singular_dxi(torch.ones_like(tau), tau, da)
        lift = (1 - torch.exp(-da * tau)) * self.steady(xi, da)
        # h(xi) = 0.5 * xi^2 satisfies h(0) = 0, h'(0) = 0, h'(1) = 1
        correction = 0.5 * (xi ** 2) * b
        return lift + correction

    def v_neural(self, xi, tau, log_da):
        """Boundary-preserving neural remainder: vanishes at ξ=0, has zero derivative at ξ=1, vanishes at τ=0."""
        eta = xi * (2.0 - xi)
        z = self._normalise(eta, tau, log_da)
        return tau * eta * self.mlp(z)

    def v(self, xi, tau, log_da):
        da = 10.0 ** log_da
        return self.v0(xi, tau, da) + self.v_neural(xi, tau, log_da)

    def u(self, xi, tau, log_da):
        da = 10.0 ** log_da
        return self.singular(xi, tau, da) + self.v(xi, tau, log_da)

    def residual(self, xi, tau, log_da):
        """PDE residual of u (= residual of v, because φ solves the PDE exactly)."""
        xi = xi.requires_grad_(True)
        tau = tau.requires_grad_(True)
        v = self.v(xi, tau, log_da)
        v_t, v_x = torch.autograd.grad(v, (tau, xi), torch.ones_like(v), create_graph=True)
        v_xx = torch.autograd.grad(v_x, xi, torch.ones_like(v_x), create_graph=True)[0]
        da = 10.0 ** log_da
        return v_t - v_xx + da * v, da

    def complete_pde_residual(self, xi, tau, log_da):
        """PDE residual by differentiating complete reconstructed u = φ + v directly."""
        xi = xi.requires_grad_(True)
        tau = tau.requires_grad_(True)
        u = self.u(xi, tau, log_da)
        u_t, u_x = torch.autograd.grad(u, (tau, xi), torch.ones_like(u), create_graph=True)
        u_xx = torch.autograd.grad(u_x, xi, torch.ones_like(u_x), create_graph=True)[0]
        da = 10.0 ** log_da
        return u_t - u_xx + da * u, da

    def neumann_residual(self, tau, log_da):
        """u_ξ(1, τ) (identically 0 by construction in exact boundary ansatz)."""
        xi = torch.ones_like(tau).requires_grad_(True)
        u = self.u(xi, tau, log_da)
        return torch.autograd.grad(u, xi, torch.ones_like(u), create_graph=True)[0]

    def flux_in(self, tau, log_da, create_graph: bool = False):
        """Interface flux −u_ξ(0, τ) directly evaluated on the complete reconstructed solution."""
        xi = torch.zeros_like(tau).requires_grad_(True)
        u = self.u(xi, tau, log_da)
        u_x = torch.autograd.grad(u, xi, torch.ones_like(u), create_graph=create_graph)[0]
        return -u_x

    def mass_balance_residual(self, tau, log_da, n_quad: int = 64, create_graph: bool = False):
        """Mass-balance defect on complete reconstructed solution u = φ + v:
            defect = d/dt ∫₀¹ u dξ − (−u_ξ(0, τ) − Da ∫₀¹ u dξ) = dM/dτ − flux_in + Da M.
        """
        device = tau.device
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        xq = torch.tensor(0.5 * (nodes + 1), dtype=torch.float32, device=device)
        wq = torch.tensor(0.5 * weights, dtype=torch.float32, device=device)

        n_pts = tau.shape[0]
        t_safe = torch.clamp(tau, min=1e-4).requires_grad_(True)
        da = 10.0 ** log_da

        X = xq.repeat(n_pts).unsqueeze(1)
        Tg = t_safe.repeat_interleave(n_quad, dim=0)
        Lg = log_da.repeat_interleave(n_quad, dim=0)

        u = self.u(X, Tg, Lg)
        u_t = torch.autograd.grad(u, Tg, torch.ones_like(u), create_graph=create_graph)[0]

        u_grid = u.view(n_pts, n_quad)
        ut_grid = u_t.view(n_pts, n_quad)
        mass = (u_grid * wq).sum(dim=1, keepdim=True)
        dM_dt = (ut_grid * wq).sum(dim=1, keepdim=True)

        fl = self.flux_in(t_safe, log_da, create_graph=create_graph)
        return dM_dt - fl + da * mass


def _sample_collocation(cfg: PINNConfig, n: int, device, gen):
    # 50% uniform in space, 50% quadratic (r^2) to resolve boundary layer near xi=0 at high Da
    r_xi = torch.rand(n, 1, device=device, generator=gen)
    mask_xi = torch.rand(n, 1, device=device, generator=gen) < 0.5
    xi = torch.where(mask_xi, r_xi, r_xi ** 2)
    # Denser sampling at early times where the solution evolves fastest (τ = τ_end r²).
    tau = cfg.tau_end * torch.rand(n, 1, device=device, generator=gen) ** 2
    log_da = cfg.log10_da_min + (cfg.log10_da_max - cfg.log10_da_min) * torch.rand(n, 1, device=device, generator=gen)
    return xi, tau, log_da


def _sample_bc(cfg: PINNConfig, n: int, device, gen):
    tau = cfg.tau_end * torch.rand(n, 1, device=device, generator=gen)
    log_da = cfg.log10_da_min + (cfg.log10_da_max - cfg.log10_da_min) * torch.rand(n, 1, device=device, generator=gen)
    return tau, log_da


def _sample_balance(cfg: PINNConfig, n: int, device, gen):
    # 50% uniform, 50% r^2 to cover both early-time transient and steady hold
    r = torch.rand(n, 1, device=device, generator=gen)
    mask = torch.rand(n, 1, device=device, generator=gen) < 0.5
    tau = cfg.tau_end * torch.where(mask, r, r ** 2)
    log_da = cfg.log10_da_min + (cfg.log10_da_max - cfg.log10_da_min) * torch.rand(n, 1, device=device, generator=gen)
    return tau, log_da


def loss_terms(model: ReactionDiffusionPINN, cfg: PINNConfig, device, gen) -> dict[str, torch.Tensor]:
    xi, tau, lda = _sample_collocation(cfg, cfg.n_collocation, device, gen)
    r, da = model.residual(xi, tau, lda)
    l_pde = torch.mean((r / (1 + da) ** cfg.residual_weight_power) ** 2)
    total = l_pde
    out = {"pde": l_pde}
    if cfg.lambda_bc > 0:
        tb, ldab = _sample_bc(cfg, cfg.n_bc, device, gen)
        l_bc = torch.mean(model.neumann_residual(tb, ldab) ** 2)
        total = total + cfg.lambda_bc * l_bc
        out["bc"] = l_bc
    if cfg.lambda_balance > 0:
        tg, ldg = _sample_balance(cfg, cfg.n_balance, device, gen)
        g = model.mass_balance_residual(tg, ldg, n_quad=cfg.n_quad, create_graph=True)
        l_bal = torch.mean(g ** 2)
        total = total + cfg.lambda_balance * l_bal
        out["balance"] = l_bal
    return {"total": total, **out}


def train(cfg: PINNConfig, out_dir: Path, log_every: int = 500) -> dict:
    device = require_cuda()
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    model = ReactionDiffusionPINN(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.adam_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.adam_iters, eta_min=cfg.adam_lr * 0.01)
    history = []
    t0 = time.perf_counter()
    for it in range(1, cfg.adam_iters + 1):
        opt.zero_grad(set_to_none=True)
        terms = loss_terms(model, cfg, device, gen)
        terms["total"].backward()
        opt.step(); sched.step()
        if it % log_every == 0 or it == 1:
            rec = {"phase": "adam", "iter": it, **{k: float(v.detach()) for k, v in terms.items()}, "elapsed_s": time.perf_counter() - t0}
            history.append(rec)
            print(json.dumps(rec), flush=True)
    # L-BFGS refinement on a fixed batch (deterministic objective required by L-BFGS)
    fixed_gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    big = PINNConfig(**{**asdict(cfg), "n_collocation": cfg.n_collocation * 2, "n_bc": cfg.n_bc * 2, "n_balance": cfg.n_balance * 2})
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg.lbfgs_iters, history_size=50,
                              line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)
    state = fixed_gen.get_state()

    def closure():
        fixed_gen.set_state(state)
        lbfgs.zero_grad(set_to_none=True)
        terms = loss_terms(model, big, device, fixed_gen)
        terms["total"].backward()
        return terms["total"]

    lbfgs.step(closure)
    fixed_gen.set_state(state)
    terms = loss_terms(model, big, device, fixed_gen)
    rec = {"phase": "lbfgs_end", **{k: float(v.detach()) for k, v in terms.items()}, "elapsed_s": time.perf_counter() - t0}
    history.append(rec)
    print(json.dumps(rec), flush=True)
    train_s = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)}, out_dir / "rd_pinn.pt")
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    meta = {"train_seconds": train_s, "device": torch.cuda.get_device_name(0),
            "n_params": sum(p.numel() for p in model.parameters()), "config": asdict(cfg),
            "final_losses": history[-1]}
    (out_dir / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load(path: Path) -> ReactionDiffusionPINN:
    device = require_cuda()
    ck = torch.load(path, map_location=device, weights_only=True)
    model = ReactionDiffusionPINN(PINNConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_field(model: ReactionDiffusionPINN, xi: np.ndarray, tau: np.ndarray, Da: float) -> np.ndarray:
    device = next(model.parameters()).device
    X, Tt = np.meshgrid(xi, tau)
    x = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    t = torch.tensor(Tt.reshape(-1, 1), dtype=torch.float32, device=device)
    l = torch.full_like(x, math.log10(Da))
    return model.u(x, t, l).cpu().numpy().reshape(len(tau), len(xi))
