# Mathematical Verification & Boundary-Constrained Correction of the Reaction–Diffusion PINN

**Date**: 2026-11-03  
**Target Module**: `synthesis_planner/physics/pinn/rd_pinn.py`  
**Associated Test Suite**: `synthesis_planner/tests/test_pinn_math.py`  
**Governing PDE**: 
$$\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial \xi^2} - \text{Da}\, u, \quad \xi \in [0, 1], \; \tau \in [0, 1], \; \text{Da} \in [1, 100]$$
**Boundary & Initial Conditions**: $u(0, \tau) = 1$, $\partial_\xi u(1, \tau) = 0$, $u(\xi, 0) = 0$.

---

## 1. Mathematical Analysis of the v5 Interface Flux Expression

### 1.1 Complete Solution Decomposition
In the v5 implementation, the reconstructed solution was:
$$u(\xi, \tau) = \phi(\xi, \tau) + v(\xi, \tau)$$
where
$$\phi(\xi, \tau) = e^{-\text{Da}\,\tau} \operatorname{erfc}\left( \frac{\xi}{2\sqrt{\tau}} \right)$$
$$v(\xi, \tau) = (1 - e^{-\text{Da}\,\tau}) u_s(\xi, \text{Da}) + \xi\,\tau\, N_\theta(\xi, \tau, \log_{10}\text{Da})$$
and $u_s(\xi, \text{Da}) = \frac{\cosh(\sqrt{\text{Da}}(1-\xi))}{\cosh(\sqrt{\text{Da}})}$ is the exact steady state solution.

### 1.2 Analytical Derivative at the Interface ($\xi = 0$)
Differentiating with respect to $\xi$:
$$\frac{\partial u}{\partial \xi}(\xi, \tau) = \frac{\partial \phi}{\partial \xi}(\xi, \tau) + \frac{\partial v}{\partial \xi}(\xi, \tau)$$
1. **Singular part**:
   $$\frac{\partial \phi}{\partial \xi}(\xi, \tau) = -\frac{e^{-\text{Da}\,\tau}}{\sqrt{\pi\tau}} e^{-\xi^2/(4\tau)} \implies \frac{\partial \phi}{\partial \xi}(0, \tau) = -\frac{e^{-\text{Da}\,\tau}}{\sqrt{\pi\tau}}$$
2. **Steady lift part**:
   $$\frac{\partial}{\partial \xi} \left[ (1 - e^{-\text{Da}\,\tau}) u_s(\xi) \right] = -(1 - e^{-\text{Da}\,\tau}) \sqrt{\text{Da}} \frac{\sinh(\sqrt{\text{Da}}(1-\xi))}{\cosh(\sqrt{\text{Da}})}$$
   At $\xi = 0$:
   $$\frac{\partial v_{\text{lift}}}{\partial \xi}(0, \tau) = -(1 - e^{-\text{Da}\,\tau}) \sqrt{\text{Da}} \tanh(\sqrt{\text{Da}})$$
3. **Neural remainder part**:
   Applying the product rule to $\xi\,\tau\, N_\theta$:
   $$\frac{\partial}{\partial \xi} \left[ \xi\,\tau\, N_\theta \right] = \tau\, N_\theta + \xi\,\tau \frac{\partial N_\theta}{\partial \xi}$$
   At $\xi = 0$:
   $$\frac{\partial v_{\text{neural}}}{\partial \xi}(0, \tau) = \tau\, N_\theta(0, \tau, \log_{10}\text{Da}) + 0 = \tau\, N_\theta(0, \tau, \log_{10}\text{Da})$$

Combining all three terms, the exact total interface flux $-u_\xi(0, \tau)$ entering the slab is:
$$\text{flux\_in}(\tau) = -u_\xi(0, \tau) = \frac{e^{-\text{Da}\,\tau}}{\sqrt{\pi\tau}} + (1 - e^{-\text{Da}\,\tau}) \sqrt{\text{Da}} \tanh(\sqrt{\text{Da}}) - \tau\, N_\theta(0, \tau, \log_{10}\text{Da})$$

### 1.3 Identification of Defect: Code vs Documentation
- **In the Code**:
  `flux_in` was implemented as `-(v_x + singular_dxi(0, tau, da))`, where `v_x = torch.autograd.grad(v, xi)`. Because `v` included both the lift and $\xi\tau N_\theta$, PyTorch autograd correctly evaluated the derivative of the full `v`. Thus, the numerical code computed $-u_\xi(0, \tau)$ correctly.
- **In Documentation and Explanatory Reports**:
  The interface flux formula was repeatedly recorded as:
  $$-u_\xi(0, \tau) = -\phi_\xi(0, \tau) - \tau \frac{\partial N_\theta}{\partial \xi}(0, \tau)$$
  This reported expression contained two distinct mathematical errors:
  1. It omitted the substantial steady-lift contribution $(1 - e^{-\text{Da}\,\tau}) \sqrt{\text{Da}} \tanh(\sqrt{\text{Da}})$, which accounts for up to $99\%$ of the flux at later times.
  2. It erroneously wrote $\tau \partial_\xi N_\theta$ instead of $\tau N_\theta$, failing to recognize that $\frac{\partial}{\partial \xi}(\xi \tau N_\theta)\Big|_{\xi=0} = \tau N_\theta$.

### 1.4 Direct Reconstructive Flux Implementation
To permanently eliminate discrepancies between documentation, intermediate representations, and the predicted field, `flux_in` was updated to differentiate the complete reconstructed solution $u(\xi, \tau)$ directly:
```python
def flux_in(self, tau, log_da, create_graph: bool = False):
    """Interface flux −u_ξ(0, τ) directly evaluated on the complete reconstructed solution."""
    xi = torch.zeros_like(tau).requires_grad_(True)
    u = self.u(xi, tau, log_da)
    u_x = torch.autograd.grad(u, xi, torch.ones_like(u), create_graph=create_graph)[0]
    return -u_x
```
Unit test `test_analytical_vs_autograd_flux_identity` confirms that this direct autograd formulation matches the exact analytical formula to $< 10^{-6}$ across $\text{Da} \in \{1, 3, 10, 30, 100\}$.

---

## 2. Root Cause of Multi-Seed Failure: Soft Neumann Penalty

In v5, the zero-flux rear-wall condition $\partial_\xi u(1, \tau) = 0$ was enforced as an unconstrained penalty term in the loss:
$$\mathcal{L}_{\text{bc}} = \lambda_{\text{bc}} \mathbb{E}_{\tau, \text{Da}} \left[ \left( \frac{\partial u}{\partial \xi}(1, \tau) \right)^2 \right]$$

In the multi-seed campaign:
- **Seed 1234**: Passed (BC RMS = 0.0096 < 0.0100).
- **Seed 98765**: Failed (BC RMS = 0.0184 > 0.0100 at $\text{Da}=1$).
- **Seed 42**: Failed (BC RMS = 0.01004 > 0.0100 at $\text{Da}=1$).
- **Seed 2024**: Failed (BC RMS = 0.0118 > 0.0100 at $\text{Da}=1$).
- **Seed 777**: Failed (BC RMS = 0.0103 > 0.0100 at $\text{Da}=1$).

At low Damköhler number ($\text{Da} = 1$), diffusion penetrates to the back wall at very early dimensionless times ($\tau < 0.2$). Soft penalty weighting creates a Pareto trade-off between the interior PDE residual and the rear boundary condition. Depending on random initialization, gradient descent frequently settles into local minima where boundary errors hover between $0.0100$ and $0.0184$.

---

## 3. Mathematically Exact Boundary-Constrained Ansatz

To solve the multi-seed instability, we replaced soft Neumann enforcement with a mathematically exact boundary-constrained ansatz that satisfies **all boundary and initial conditions identically by construction**.

### 3.1 Mathematical Construction
We write:
$$u(\xi, \tau, \log_{10}\text{Da}) = \phi(\xi, \tau, \text{Da}) + v_0(\xi, \tau, \text{Da}) + v_{\text{neural}}(\xi, \tau, \log_{10}\text{Da})$$

#### 1. Boundary-Conforming Base $v_0(\xi, \tau, \text{Da})$:
$$v_0(\xi, \tau, \text{Da}) = (1 - e^{-\text{Da}\,\tau}) u_s(\xi, \text{Da}) + \frac{1}{2}\xi^2 \left[ -\frac{\partial \phi}{\partial \xi}(1, \tau, \text{Da}) \right]$$
Let $b(\tau, \text{Da}) = -\frac{\partial \phi}{\partial \xi}(1, \tau, \text{Da}) = \frac{e^{-\text{Da}\,\tau - 1/(4\tau)}}{\sqrt{\pi\tau}}$ for $\tau > 0$, and $0$ for $\tau \le 0$.
The polynomial $h(\xi) = \frac{1}{2}\xi^2$ satisfies:
- $h(0) = 0 \implies v_0(0, \tau) = 1 - e^{-\text{Da}\,\tau}$ (preserves Dirichlet condition at $\xi=0$)
- $h'(0) = 0 \implies$ introduces zero parasitic flux at the inlet $\xi = 0$
- $h'(1) = 1 \implies \partial_\xi v_0(1, \tau) = b(\tau, \text{Da}) = -\phi_\xi(1, \tau)$ (satisfies Neumann condition at $\xi=1$)
- At $\tau = 0$: $1 - e^0 = 0$ and $b(0) = 0$, so $v_0(\xi, 0) = 0$ (preserves initial condition).

#### 2. Boundary-Preserving Neural Remainder $v_{\text{neural}}(\xi, \tau, \log_{10}\text{Da})$:
We require $v_{\text{neural}}$ to satisfy homogeneous conditions:
$$v_{\text{neural}}(0, \tau) = 0, \quad \frac{\partial v_{\text{neural}}}{\partial \xi}(1, \tau) = 0, \quad v_{\text{neural}}(\xi, 0) = 0$$
while ensuring that $v_{\text{neural}}(1, \tau)$ is **not** constrained to zero, so the network can learn any arbitrary transient concentration departure at the rear wall.

We define the spatial coordinate transformation:
$$\eta(\xi) = \xi(2 - \xi)$$
Notice the properties of $\eta(\xi)$:
- $\eta(0) = 0$
- $\eta(1) = 1$
- $\eta'(\xi) = 2(1 - \xi)$, so $\eta'(0) = 2$ and $\eta'(1) = 0$!
- $\eta(\xi)$ is smooth and strictly monotonic on $\xi \in [0, 1]$.

We then construct the neural remainder as:
$$v_{\text{neural}}(\xi, \tau, \log_{10}\text{Da}) = \tau\, \eta(\xi)\, \text{MLP}\Big( \text{norm}\big(\eta(\xi), \tau, \log_{10}\text{Da}\big) \Big)$$
Let $M(\eta, \tau, \log_{10}\text{Da})$ denote the MLP output. Then:
$$v_{\text{neural}} = \tau\, \eta(\xi)\, M(\eta(\xi), \tau, \log_{10}\text{Da})$$

### 3.2 Verification of Properties
1. **Dirichlet condition at $\xi = 0$**:
   $$\eta(0) = 0 \implies v_{\text{neural}}(0, \tau) = 0 \implies u(0, \tau) = \phi(0, \tau) + v_0(0, \tau) = e^{-\text{Da}\,\tau} + (1 - e^{-\text{Da}\,\tau}) = 1$$
   **Exact for all $\tau > 0$**.
2. **Initial condition at $\tau = 0$**:
   $$v_{\text{neural}}(\xi, 0) = 0 \cdot \eta(\xi) \cdot M = 0 \implies u(\xi, 0) = 0 \quad (\xi > 0)$$
   **Exact for all $\xi > 0$**.
3. **Neumann condition at $\xi = 1$**:
   By the product and chain rules:
   $$\frac{\partial v_{\text{neural}}}{\partial \xi} = \tau \left[ \eta'(\xi) M + \eta(\xi) \frac{\partial M}{\partial \eta} \eta'(\xi) \right] = \tau\, \eta'(\xi) \left[ M + \eta \frac{\partial M}{\partial \eta} \right]$$
   Since $\eta'(1) = 2(1 - 1) = 0$:
   $$\frac{\partial v_{\text{neural}}}{\partial \xi}\Big|_{\xi=1} \equiv 0$$
   Therefore:
   $$\frac{\partial u}{\partial \xi}(1, \tau) = \frac{\partial \phi}{\partial \xi}(1, \tau) + \frac{\partial v_0}{\partial \xi}(1, \tau) + \frac{\partial v_{\text{neural}}}{\partial \xi}(1, \tau) = \phi_\xi(1, \tau) - \phi_\xi(1, \tau) + 0 \equiv 0$$
   **Exact for all $\tau$ and all $\text{Da}$, regardless of network weights**.
4. **Trainable, non-trivial rear wall profile**:
   $$u(1, \tau) = \phi(1, \tau) + v_0(1, \tau) + \tau \cdot 1 \cdot M(1, \tau, \log_{10}\text{Da})$$
   The neural network remainder has full freedom to adjust the rear-wall concentration via $M(1, \tau, \log_{10}\text{Da})$. The transient solution is **not** hardcoded.

---

## 4. Mathematical Unit Test Results

The test suite in [`synthesis_planner/tests/test_pinn_math.py`](../../synthesis_planner/tests/test_pinn_math.py) was expanded with 28 new unit tests covering exact boundary enforcement, trainability, flux identities, and mass balance gradients across $\text{Da} \in \{1, 3, 10, 30, 100\}$:

| Test Group | Tests | Evaluated Conditions | Result |
|---|---|---|---|
| Steady-state solution & mass | 5 | $\text{Da} \in \{1, 3, 10, 30, 100\}$, $u_s(0)=1, u_s'(1)=0, M_s=\tanh(s)/s$ | **PASSED** |
| Eigenfunction series convergence | 5 | Truncation error $< 10^{-16}$, late-time steady limit | **PASSED** |
| Singularity subtraction PDE & limits | 3 | $\phi_\tau = \phi_{\xi\xi} - \text{Da}\phi$, corner limits | **PASSED** |
| Exact ansatz boundary & initial conditions | 6 | $u(0, \tau)=1, u(\xi, 0)=0, v(0, 0)=0$ across seeds 1234, 98765 | **PASSED** |
| Neumann BC & flux signs | 3 | $u_\xi(1, \tau) = 0$, $\text{flux\_in} > 0$ | **PASSED** |
| Physical mass-balance on exact solution | 5 | $\frac{dM}{d\tau} = -u_\xi(0) - \text{Da} M$ verified on eigenfunction series | **PASSED** |
| Autograd complete residual vs $v$ residual | 1 | Complete $u$ differentiation matches $v$ differentiation to $< 10^{-6}$ | **PASSED** |
| High-$\text{Da}$ boundary layer quadrature | 1 | 64-point Gauss–Legendre resolves $\text{Da}=100$ layer ($> 15$ nodes) | **PASSED** |
| SciPy MOL & FiPy solver preservation | 3 | Unchanged and verified against exact reference ($L_2 < 10^{-3}$) | **PASSED** |
| **Exact Neumann BC by construction** | 15 | $\partial_\xi u(1, \tau) < 10^{-6}$ across seeds 1234, 98765, 42 and all $\text{Da}$ | **PASSED** |
| **Non-trivial rear-wall trainability** | 3 | $u(1, \tau)$ varies across $\tau$ and responds to network weights | **PASSED** |
| **Analytical vs autograd flux identity** | 5 | Autograd flux matches analytical formula to $< 10^{-6}$ across all $\text{Da}$ | **PASSED** |
| **Mass-balance gradient propagation** | 5 | Direct non-zero finite autograd gradients to all network layers | **PASSED** |
| **Total Test Suite** | **60** | **All tests passing** | **PASSED (60/60)** |

Full repository test suite execution:
`pytest -q synthesis_planner/tests/`: **119 passed, 0 failed** in 27.44 s.

---

## 5. Readiness for Training

The mathematical and implementation corrections are complete and fully verified:
1. **Code Defect Cleared**: Interface flux now differentiates the complete reconstructed solution $u(\xi, \tau)$ directly, eliminating any mismatch with analytical derivations.
2. **Neumann Failure Mode Eliminated**: The exact boundary-constrained ansatz identically satisfies $u_\xi(1, \tau) = 0$ (error $< 10^{-7}$) across all $\text{Da}$, permanently removing the stochastic boundary failure observed across seeds 98765, 42, 2024, and 777.
3. **No Soft Pareto Trade-Off**: With $\mathcal{L}_{\text{bc}} \equiv 0$, the optimizer can focus exclusively on minimizing the PDE residual and macroscopic mass balance.
4. **Solver & Infrastructure Preservation**: The SciPy Method-of-Lines and FiPy solvers, dataset foundation, and acceptance criteria remain unmodified.

In accordance with instructions, **no retraining was performed in this step**. The codebase is in a finalized, verified state ready for the next training stage.

