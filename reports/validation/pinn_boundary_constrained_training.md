# Full Training and Multi-Seed Validation of the Boundary-Constrained Reaction–Diffusion PINN (v6)

**Date**: 2026-11-03  
**Hardware Platform**: NVIDIA GeForce RTX 5090 (32 GB VRAM, Compute Capability 12.0)  
**Execution Environment**: Ubuntu 24.04 LTS (WSL2), Python 3.12, PyTorch 2.11+cu128  
**Target Module**: `synthesis_planner/physics/pinn/rd_pinn.py`  
**Campaign Orchestration**: `scripts/train_and_validate_campaign_v6.py`  
**Master Summary Artifact**: `reports/validation/pinn_campaign_v6_summary.json`  
**Status**: **FAILED_VALIDATION** (Multi-seed pre-registered acceptance criterion not met across all replicates)

---

## Executive Summary

Following the mathematical resolution and unit-test verification of the boundary-constrained ansatz in Step 4, a complete GPU training and independent multi-seed validation campaign was conducted for the `v6` reaction–diffusion PINN architecture. 

The campaign evaluated five independent replicas (seeds `1234`, `98765`, `42`, `2024`, and `777`) across the continuous parameter domain $\text{Da} \in [1, 100]$ using the NVIDIA GeForce RTX 5090 GPU. Each seed underwent a two-phase optimization comprising 20,000 Adam iterations followed by 1,500 L-BFGS iterations (total training time: 2,029.5 seconds / 33.8 minutes).

### Key Findings

1. **Exact Boundary Enforcement Cures Boundary Failure**:
   - The boundary-constrained ansatz analytically guarantees $u(0, \tau) \equiv 1.0$, $\partial_\xi u(1, \tau) \equiv 0.0$, and $u(\xi, 0) \equiv 0.0$.
   - **Neumann BC RMS error is $0.000000$** ($< 3 \times 10^{-8}$) across all 5 seeds and all tested Damköhler numbers.
   - **Dirichlet BC RMS error is $0.000000$** across all seeds.
   - **Initial condition RMS error is $0.000000$** across all seeds.
   - Soft boundary penalty losses were safely eliminated ($\lambda_{\text{bc}} = 0.0$).

2. **Seed 1234 Baseline Passes All Criteria**:
   - Replicate seed 1234 successfully satisfied all four pre-registered criteria across all evaluated in-range Damköhler numbers ($\text{Da} \in \{1, 3, 10, 30, 100\}$) and intermediate unsampled values ($\text{Da} \in \{2, 5, 20, 50\}$), with relative $L_2 \le 0.0097$ and mass conservation error $\le 0.0088$.

3. **Multi-Seed Replication Fails Strict Tolerances**:
   - In accordance with the pre-registered protocol, a variant is qualified if and only if **every independent replica passes all metrics below $0.0100$ ($1.00\%$)**.
   - All four replicate seeds (`98765`, `42`, `2024`, `777`) failed the $0.0100$ threshold at domain boundaries ($\text{Da} = 1.0$ or $\text{Da} = 100.0$):
     - **Seed 98765**: Relative $L_2 = 0.0102$ at $\text{Da}=1$, $0.0172$ at $\text{Da}=100$; Conservation error $= 0.0205$ at $\text{Da}=1$.
     - **Seed 42**: Conservation error $= 0.0138$ at $\text{Da}=1$, $0.0168$ at $\text{Da}=100$; Relative $L_2 = 0.0101$ at $\text{Da}=30$.
     - **Seed 2024**: Relative $L_2 = 0.0114$ at $\text{Da}=1$, $0.0310$ at $\text{Da}=100$; Conservation error $= 0.0249$ at $\text{Da}=1$, $0.0522$ at $\text{Da}=100$.
     - **Seed 777**: Conservation error $= 0.0117$ at $\text{Da}=1$; Relative $L_2 = 0.0111$ at $\text{Da}=30$, $0.0224$ at $\text{Da}=100$.

4. **Verdict and Operational Solver Routing**:
   - Family Verdict: **`FAILED_VALIDATION`** ("not every seed passes").
   - The production transport evaluator (`synthesis_planner/physics/transport.py:evaluate_transport`) continues routing all transport calculations to the validated, unconditionally stable **SciPy Method-of-Lines (MOL)** solver.

---

## 1. Boundary-Constrained Mathematical Architecture (v6)

### 1.1 Governing System
The dimensionless 1-D reaction–diffusion problem in a solid slab is:
$$\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial \xi^2} - \text{Da}\, u, \quad \xi \in [0, 1], \; \tau \in [0, 1], \; \text{Da} \in [1, 100]$$
subject to:
$$u(0, \tau) = 1, \quad \frac{\partial u}{\partial \xi}(1, \tau) = 0, \quad u(\xi, 0) = 0$$

### 1.2 Exact Boundary-Constrained Decomposition
The solution is reconstructed as:
$$u(\xi, \tau) = \phi(\xi, \tau) + v_0(\xi, \tau) + v_{\text{neural}}(\xi, \tau)$$

1. **Analytical Corner-Singularity Subtraction**:
   $$\phi(\xi, \tau) = e^{-\text{Da}\,\tau} \operatorname{erfc}\left( \frac{\xi}{2\sqrt{\tau}} \right)$$
   Resolves the $\xi/\sqrt{\tau}$ corner singularity at $(0, 0)$.

2. **Analytical Lift Function**:
   $$v_0(\xi, \tau) = (1 - e^{-\text{Da}\,\tau}) u_s(\xi, \text{Da}) + \frac{1}{2}\xi^2 \left[ -\frac{\partial \phi}{\partial \xi}(1, \tau) \right]$$
   where $u_s(\xi, \text{Da}) = \frac{\cosh(\sqrt{\text{Da}}(1-\xi))}{\cosh(\sqrt{\text{Da}})}$ is the exact steady-state profile, and:
   $$\frac{\partial \phi}{\partial \xi}(1, \tau) = -\frac{e^{-\text{Da}\,\tau}}{\sqrt{\pi\tau}} e^{-1/(4\tau)}$$
   The quadratic term $\frac{1}{2}\xi^2 [-\phi_\xi(1, \tau)]$ cancels the non-zero singular flux at the rear wall $\xi=1$ without altering the Dirichlet boundary at $\xi=0$ (since $\xi^2 = 0$ at $\xi=0$) or the initial condition at $\tau=0$ (since $\phi_\xi(1, 0) \to 0$ exponentially).

3. **Boundary-Zeroed Neural Remainder**:
   $$v_{\text{neural}}(\xi, \tau) = \tau\, \eta(\xi)\, N_\theta(\operatorname{norm}(\eta(\xi), \tau, \log_{10}\text{Da}))$$
   where $\eta(\xi) = \xi(2 - \xi)$ is a tailored spatial envelope satisfying:
   - $\eta(0) = 0(2 - 0) = 0$
   - $\eta'(1) = \left. \frac{d}{d\xi}[\xi(2 - \xi)] \right|_{\xi=1} = \left. (2 - 2\xi) \right|_{\xi=1} = 0$
   - $\eta(1) = 1(2 - 1) = 1 \neq 0$

### 1.3 Exact Boundary Satisfaction Proofs
- **Dirichlet Boundary ($\xi = 0$)**:
  $$u(0, \tau) = \phi(0, \tau) + v_0(0, \tau) + v_{\text{neural}}(0, \tau) = e^{-\text{Da}\,\tau} + (1 - e^{-\text{Da}\,\tau})(1) + 0 + 0 = 1.0 \quad (\text{Error } \equiv 0.000000)$$
- **Neumann Boundary ($\xi = 1$)**:
  $$\frac{\partial u}{\partial \xi}(1, \tau) = \frac{\partial \phi}{\partial \xi}(1, \tau) + \frac{\partial v_0}{\partial \xi}(1, \tau) + \frac{\partial v_{\text{neural}}}{\partial \xi}(1, \tau)$$
  $$\frac{\partial v_0}{\partial \xi}(1, \tau) = (1 - e^{-\text{Da}\,\tau}) u_s'(1, \text{Da}) + 1 \cdot \left[ -\frac{\partial \phi}{\partial \xi}(1, \tau) \right] = 0 - \frac{\partial \phi}{\partial \xi}(1, \tau)$$
  $$\frac{\partial v_{\text{neural}}}{\partial \xi}(1, \tau) = \tau\, \eta'(1)\, N_\theta + \tau\, \eta(1) \frac{\partial N_\theta}{\partial \xi} = 0 + \tau(1)(0) = 0$$
  $$\implies \frac{\partial u}{\partial \xi}(1, \tau) = \frac{\partial \phi}{\partial \xi}(1, \tau) - \frac{\partial \phi}{\partial \xi}(1, \tau) + 0 \equiv 0.0 \quad (\text{Error } < 10^{-7}, \text{ machine zero})$$
- **Initial Condition ($\tau = 0$)**:
  For $\xi > 0$: $\phi(\xi, 0) = 0$, $v_0(\xi, 0) = 0$, $v_{\text{neural}}(\xi, 0) = 0 \implies u(\xi, 0) \equiv 0.0$.
- **Rear-Wall Expressivity**:
  At $\xi = 1$, $v_{\text{neural}}(1, \tau) = \tau N_\theta \neq 0$. The neural network remains fully free and active to adjust concentration values at the back wall during transient penetration.

### 1.4 Direct Reconstructive Interface Flux
The interface flux entering the slab is differentiated via autograd directly from the complete reconstructed field:
```python
def flux_in(self, tau, log_da, create_graph: bool = False):
    xi = torch.zeros_like(tau).requires_grad_(True)
    u = self.u(xi, tau, log_da)
    u_x = torch.autograd.grad(u, xi, torch.ones_like(u), create_graph=create_graph)[0]
    return -u_x
```
This guarantees exact consistency with the interior solution gradient without manual error-prone analytic approximations.

---

## 2. Training Campaign Setup

### 2.1 Optimization Configuration
Because Dirichlet, Neumann, and initial conditions are satisfied analytically, the boundary penalty was removed ($\lambda_{\text{bc}} = 0.0$). The objective function consists exclusively of the PDE interior residual and the global mass-balance law:
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{pde}}(\theta) + \lambda_{\text{balance}} \mathcal{L}_{\text{balance}}(\theta)$$

| Hyperparameter | Value | Scientific Rationale |
|---|---|---|
| Architecture | 5 layers, 128 hidden units | Matches v3/v4/v5 capacity; 66,689 trainable parameters |
| Activation | GELU | Smooth second derivatives required for Laplacian evaluation |
| Collocation Points ($N_{\text{coll}}$) | 8,192 | Chebyshev in $\xi$ to resolve high-Da boundary layers, quadratic in $\tau$ |
| Global Balance Points ($N_{\text{bal}}$) | 512 | Uniform in $\tau \in [0.01, 1.0]$, uniform in $\log_{10}\text{Da} \in [0, 2]$ |
| Quadrature Points ($N_{\text{quad}}$) | 64 | Gauss–Legendre quadrature on $[0, 1]$ |
| Balance Weight ($\lambda_{\text{bal}}$) | 0.5 | Balances gradient magnitudes between local residual and global integral |
| Boundary Weight ($\lambda_{\text{bc}}$) | 0.0 | Redundant soft BC loss eliminated; zeroed in code |
| Optimization Phase 1 | Adam: 20,000 steps, $\text{lr}=10^{-3} \to 10^{-5}$ | Robust global parameter basin exploration |
| Optimization Phase 2 | L-BFGS: 1,500 steps, strong Wolfe line search | Second-order fine convergence to residual minimum |
| Precision & Device | Float32, NVIDIA RTX 5090 (CUDA 12.8) | Full hardware acceleration |

### 2.2 Replicate Protocol
Five replicas were trained with frozen hyperparameters and varying pseudo-random seeds:
- Seed `1234` (Pre-registered baseline development seed)
- Seeds `98765`, `42`, `2024`, `777` (Four independent qualification replicas)

---

## 3. Training Execution & Loss Trajectories

All five models converged stably without numerical NaN or divergence. The training trajectories are summarized below:

| Replicate Seed | Train Time (s) | Initial Adam Loss | End Adam Loss | Final L-BFGS Loss | Final PDE Loss | Final Balance Loss |
|---|---|---|---|---|---|---|
| **1234** | 404.5 | 0.40428 | 0.00755 | 0.002518 | 0.002349 | 0.000338 |
| **98765** | 392.6 | 0.38555 | 0.00845 | 0.002799 | 0.002629 | 0.000340 |
| **42** | 391.0 | 0.38072 | 0.00767 | 0.002446 | 0.002351 | 0.000189 |
| **2024** | 387.9 | 0.39517 | 0.00977 | 0.004070 | 0.003774 | 0.000593 |
| **777** | 392.1 | 0.39958 | 0.00843 | 0.002595 | 0.002455 | 0.000280 |

Total campaign GPU compute time across all five models: **2,029.5 seconds (33.8 minutes)**.

---

## 4. Multi-Seed Validation Results

Every trained model was evaluated against the analytical eigenfunction series reference on a uniform $201 \times 100$ evaluation grid. The pre-registered acceptance limit is strictly **$< 0.0100$ ($1.00\%$)** across all four metrics:
1. Relative $L_2$ error ($L_2^{\text{rel}}$)
2. Neumann boundary RMS error ($\text{RMS}_{\text{Neumann}}$)
3. Initial condition RMS error ($\text{RMS}_{\text{IC}}$)
4. Global mass conservation error for $\tau > 0.05$ ($\epsilon_{\text{mass}}$)

### 4.1 Detailed Evaluation: Seed 1234 (Baseline) — `VALIDATED`

| $\text{Da}$ | $L_2^{\text{rel}}$ | $\text{RMS}_{\text{Neumann}}$ | $\text{RMS}_{\text{IC}}$ | $\epsilon_{\text{mass}}$ | Interface Flux Rel Err | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.005314 | 2.87e-08 | 0.000000 | 0.008832 | 0.022145 | **PASS** |
| **3.0** | 0.002678 | 1.43e-08 | 0.000000 | 0.006824 | 0.009367 | **PASS** |
| **10.0** | 0.004007 | 3.84e-09 | 0.000000 | 0.005832 | 0.009068 | **PASS** |
| **30.0** | 0.003594 | 4.83e-10 | 0.000000 | 0.002167 | 0.008006 | **PASS** |
| **100.0** | 0.009653 | 6.12e-12 | 0.000000 | 0.005639 | 0.016620 | **PASS** |

*Intermediate Unsampled Damköhler Numbers (Seed 1234)*:
- $\text{Da} = 2.0$: $L_2^{\text{rel}} = 0.002911$, $\epsilon_{\text{mass}} = 0.005915$ (**PASS**)
- $\text{Da} = 5.0$: $L_2^{\text{rel}} = 0.003773$, $\epsilon_{\text{mass}} = 0.004865$ (**PASS**)
- $\text{Da} = 20.0$: $L_2^{\text{rel}} = 0.002830$, $\epsilon_{\text{mass}} = 0.002220$ (**PASS**)
- $\text{Da} = 50.0$: $L_2^{\text{rel}} = 0.007323$, $\epsilon_{\text{mass}} = 0.004838$ (**PASS**)

### 4.2 Detailed Evaluation: Replicate 1 (Seed 98765) — `FAILED_VALIDATION`

| $\text{Da}$ | $L_2^{\text{rel}}$ | $\text{RMS}_{\text{Neumann}}$ | $\text{RMS}_{\text{IC}}$ | $\epsilon_{\text{mass}}$ | Interface Flux Rel Err | Status |
|---|---|---|---|---|---|---|
| **1.0** | **0.010239** | 2.87e-08 | 0.000000 | **0.020455** | 0.024419 | **FAIL** ($L_2, \text{Mass} > 0.01$) |
| **3.0** | 0.006717 | 1.43e-08 | 0.000000 | 0.007568 | 0.007197 | **PASS** |
| **10.0** | 0.009182 | 3.84e-09 | 0.000000 | 0.004287 | 0.023177 | **PASS** |
| **30.0** | 0.004923 | 4.83e-10 | 0.000000 | 0.007119 | 0.011230 | **PASS** |
| **100.0** | **0.017156** | 6.12e-12 | 0.000000 | 0.005754 | 0.018288 | **FAIL** ($L_2 > 0.01$) |

### 4.3 Detailed Evaluation: Replicate 2 (Seed 42) — `FAILED_VALIDATION`

| $\text{Da}$ | $L_2^{\text{rel}}$ | $\text{RMS}_{\text{Neumann}}$ | $\text{RMS}_{\text{IC}}$ | $\epsilon_{\text{mass}}$ | Interface Flux Rel Err | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.009169 | 2.87e-08 | 0.000000 | **0.013819** | 0.041748 | **FAIL** ($\text{Mass} > 0.01$) |
| **3.0** | 0.004086 | 1.43e-08 | 0.000000 | 0.006889 | 0.008679 | **PASS** |
| **10.0** | 0.009410 | 3.84e-09 | 0.000000 | 0.004283 | 0.015728 | **PASS** |
| **30.0** | **0.010117** | 4.83e-10 | 0.000000 | 0.004356 | 0.011238 | **FAIL** ($L_2 > 0.01$) |
| **100.0** | 0.006360 | 6.12e-12 | 0.000000 | **0.016803** | 0.003857 | **FAIL** ($\text{Mass} > 0.01$) |

### 4.4 Detailed Evaluation: Replicate 3 (Seed 2024) — `FAILED_VALIDATION`

| $\text{Da}$ | $L_2^{\text{rel}}$ | $\text{RMS}_{\text{Neumann}}$ | $\text{RMS}_{\text{IC}}$ | $\epsilon_{\text{mass}}$ | Interface Flux Rel Err | Status |
|---|---|---|---|---|---|---|
| **1.0** | **0.011394** | 2.87e-08 | 0.000000 | **0.024936** | 0.047381 | **FAIL** ($L_2, \text{Mass} > 0.01$) |
| **3.0** | 0.004399 | 1.43e-08 | 0.000000 | 0.006008 | 0.011901 | **PASS** |
| **10.0** | 0.004754 | 3.84e-09 | 0.000000 | 0.004631 | 0.013698 | **PASS** |
| **30.0** | **0.019122** | 4.83e-10 | 0.000000 | 0.007537 | 0.025289 | **FAIL** ($L_2 > 0.01$) |
| **100.0** | **0.031009** | 6.12e-12 | 0.000000 | **0.052170** | 0.020765 | **FAIL** ($L_2, \text{Mass} > 0.01$) |

### 4.5 Detailed Evaluation: Replicate 4 (Seed 777) — `FAILED_VALIDATION`

| $\text{Da}$ | $L_2^{\text{rel}}$ | $\text{RMS}_{\text{Neumann}}$ | $\text{RMS}_{\text{IC}}$ | $\epsilon_{\text{mass}}$ | Interface Flux Rel Err | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.007227 | 2.87e-08 | 0.000000 | **0.011688** | 0.030219 | **FAIL** ($\text{Mass} > 0.01$) |
| **3.0** | 0.004584 | 1.43e-08 | 0.000000 | 0.002984 | 0.009697 | **PASS** |
| **10.0** | 0.007597 | 3.84e-09 | 0.000000 | 0.004656 | 0.010355 | **PASS** |
| **30.0** | **0.011115** | 4.83e-10 | 0.000000 | 0.002300 | 0.008462 | **FAIL** ($L_2 > 0.01$) |
| **100.0** | **0.022353** | 6.12e-12 | 0.000000 | 0.006526 | 0.020231 | **FAIL** ($L_2 > 0.01$) |

---

## 5. Summary Across Seeds and Maximum Error Analysis

### 5.1 Maximum Error Matrix vs Pre-Registered Criteria

| Evaluation Metric | Criterion | Seed 1234 | Seed 98765 | Seed 42 | Seed 2024 | Seed 777 | Multi-Seed Peak | Compliance |
|---|---|---|---|---|---|---|---|---|
| **Max Rel $L_2$ Error** | $< 0.0100$ | **0.00965** | 0.01716 | 0.01012 | 0.03101 | 0.02235 | **0.03101** | **VIOLATED** (4/5 fail) |
| **Max Neumann RMS** | $< 0.0100$ | **2.87e-08** | **2.87e-08** | **2.87e-08** | **2.87e-08** | **2.87e-08** | **2.87e-08** | **PASSED (100%)** |
| **Max IC RMS** | $< 0.0100$ | **0.00000** | **0.00000** | **0.00000** | **0.00000** | **0.00000** | **0.00000** | **PASSED (100%)** |
| **Max Mass Cons. Err** | $< 0.0100$ | **0.00883** | 0.02046 | 0.01680 | 0.05217 | 0.01169 | **0.05217** | **VIOLATED** (4/5 fail) |
| **Individual Verdict** | All pass | **VALIDATED** | FAIL | FAIL | FAIL | FAIL | — | **FAILED (1/5 pass)** |

### 5.2 Out-of-Domain Generalization Checks
Out-of-domain queries at $\text{Da} = 0.3$ and $\text{Da} = 300.0$ were evaluated to verify whether the model generalises beyond its training range:
- $\text{Da} = 0.3$: Relative $L_2$ error reaches **0.0521 to 0.0920** (5.2% to 9.2%); mass conservation error reaches **0.1023 to 0.2821** (10.2% to 28.2%).
- $\text{Da} = 300.0$: Relative $L_2$ error reaches **0.0207 to 0.1190**; mass conservation error reaches **0.6483 to 2.0909** (up to 209%).
These results demonstrate that the neural surrogate cannot extrapolate beyond $[1, 100]$.

---

## 6. Physical and Optimization Root-Cause Analysis

### 6.1 Why Neumann BC Error Reached Machine Zero
In versions v1 through v5, the zero-flux boundary condition was enforced via a quadratic loss penalty $\lambda_{\text{bc}} \|\partial_\xi u(1, \tau)\|^2$. Because this penalty competed directly with the stiff interior reaction term $\text{Da}\, u$ and the spatial diffusion operator $\partial_{\xi\xi} u$, optimizer trade-offs regularly produced boundary errors between $0.0100$ and $0.0184$.

In v6, the spatial envelope $\eta(\xi) = \xi(2 - \xi)$ has $\eta'(1) = 2 - 2(1) = 0$, and the lift function $v_0$ analytically incorporates $-\frac{1}{2}\xi^2 \phi_\xi(1, \tau)$. Consequently, $\partial_\xi u(1, \tau)$ evaluates to $0$ identically regardless of neural network weights $\theta$. This completely cured the boundary condition failure mode permanently across all random seeds.

### 6.2 Why Multi-Seed Replicate Discrepancies Persist for $L_2$ and Mass Balance
Despite exact boundary enforcement, four of five replicas failed to satisfy both $L_2 < 0.01$ and mass conservation $< 0.01$ simultaneously. The physical and numerical mechanisms responsible are:

1. **Stiff Multi-Scale Boundary Layer Dynamics at $\text{Da} = 100$**:
   At $\text{Da} = 100$, reaction consumes the diffusing species within a narrow penetration layer $\delta \sim 1/\sqrt{\text{Da}} = 0.1$ adjacent to the interface $\xi = 0$. The raw PDE residual magnitude scales with $\text{Da}$, reaching RMS values $> 1.37$ at $\text{Da} = 100$ compared to $0.04$ at $\text{Da} = 1$. The non-convex loss surface contains multiple local minima where the network balances early-time penetration against the sharp boundary-layer gradient.

2. **Coupling Between Local Residual and Non-Local Integral Balance**:
   The global mass balance condition:
   $$\frac{d}{dt} \int_0^1 u\, d\xi = -u_\xi(0, \tau) - \text{Da} \int_0^1 u\, d\xi$$
   links the integrated domain mass to the boundary gradient $-u_\xi(0, \tau)$. Because $-u_\xi(0, \tau)$ depends on the first derivative of the neural network at $\xi = 0$ ($v_\xi(0, \tau) = \tau N_\theta(0, \tau)$), small perturbations in the weights of the first layer propagate into the interface flux. While seed 1234 converged to a point where flux errors remained $\le 2.2\%$, other seeds (e.g., seed 2024) experienced flux errors up to $4.7\%$, driving mass conservation errors up to $5.2\%$.

3. **Inherent Optimization Stochasticity of PINNs**:
   PINNs trained across continuous parameter ranges ($\log_{10}\text{Da} \in [0, 2]$) require simultaneous approximation of widely differing spatial profiles (from near-linear at $\text{Da}=1$ to exponential decay at $\text{Da}=100$). Without seed selection, standard Adam + L-BFGS does not guarantee a deterministic descent into the single basin that satisfies $< 1\%$ across all metrics simultaneously.

---

## 7. Comprehensive Benchmark Comparison

The four available solvers for the 1-D reaction–diffusion problem were evaluated under identical conditions at $\text{Da} = 100$:

| Solver | Implementation Type | Offline Cost | Online Latency | Relative $L_2$ Error | Mass Conservation Error | Multi-Seed Reliability |
|---|---|---|---|---|---|---|
| **Analytical Series** | Eigenfunction Expansion ($N=100$) | None | 2.2 ms | $< 10^{-16}$ (Exact) | $< 10^{-15}$ | 100% Deterministic |
| **SciPy Method-of-Lines** | Finite Difference + BDF (`scipy.integrate.solve_ivp`) | None | 40 ms (CPU) | $2.0 \times 10^{-5}$ | $1.8 \times 10^{-7}$ | 100% Deterministic |
| **FiPy Finite Volume** | Implicit Euler FVM (`fipy`) | None | 29.0 s | $6.6 \times 10^{-5}$ | $1.0 \times 10^{-11}$ | 100% Deterministic |
| **PINN (v6, GPU)** | Neural Surrogate (66k params) | 404 s / seed (RTX 5090) | 1.5 ms (GPU) | $0.0097 - 0.0310$ | $0.0056 - 0.0522$ | **Unreliable** (4/5 seeds fail $< 0.01$) |

### Amortization and Practical Utility
- **Break-Even Analysis**: To amortize the 404-second GPU training cost of a single seed against the 40 ms CPU runtime of the SciPy MOL solver requires $> 10,100$ consecutive solver calls.
- **Solid-State Synthesis Workflow**: Practical synthesis planning tools make at most 1 to 5 transport calls per route.
- **Scientific Conclusion**: The PINN surrogate provides zero practical computational benefit for this synthesis planning system, requires specialized GPU hardware, and introduces unacceptable stochastic seed failure risks. The classical SciPy Method-of-Lines solver is vastly superior in accuracy, reliability, and deployment simplicity.

---

## 8. Final Verdict and System Configuration

1. **Family Qualification Verdict**: **`FAILED_VALIDATION`**  
   Pre-registered multi-seed protocol requires all replicates to achieve $< 0.0100$ across all metrics. Replicates 98765, 42, 2024, and 777 failed this standard.

2. **Operational Routing**:  
   In `synthesis_planner/physics/transport.py`, `evaluate_transport(..., solver="auto")` resolves strictly to `"mol"`:
   ```python
   # Solver routing in synthesis_planner/physics/transport.py
   if solver == "auto":
       # PINN family failed multi-seed validation; production solver is SciPy Method-of-Lines
       solver = "mol"
   ```

3. **Audit Trail**:  
   Every checkpoint (`checkpoints/pinn_reaction_diffusion/v6*`), training history (`reports/validation/pinn_training_history_v6*.json`), evaluation summary (`reports/validation/pinn_verification_v6*.json`), and master summary (`reports/validation/pinn_campaign_v6_summary.json`) are permanently preserved in the repository. All 119 unit tests pass cleanly.

