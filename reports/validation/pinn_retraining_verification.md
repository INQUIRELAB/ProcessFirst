# Reaction–Diffusion PINN Retraining & Multi-Seed Verification Report (v5 Campaign)

**Date**: 2026-11-03  
**Hardware**: NVIDIA GeForce RTX 5090 (32 GB VRAM), CUDA 12.8, PyTorch 2.11  
**Artifact Directory**: `reports/validation/`  
**Checkpoint Directory**: `checkpoints/pinn_reaction_diffusion/v5*`  
**Governing PDE**: Dimensionless 1-D slab reaction–diffusion:
$$\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial \xi^2} - \text{Da}\, u, \quad \xi \in [0, 1], \; \tau \in [0, 1], \; \text{Da} \in [1, 100]$$
**Boundary & Initial Conditions**: $u(0, \tau) = 1$, $\partial_\xi u(1, \tau) = 0$, $u(\xi, 0) = 0$.

---

## 1. Executive Summary & Qualification Verdict

| Criterion | Pre-Registered Threshold | Multi-Seed Outcome | Verdict |
|---|---|---|---|
| **Relative $L_2$ Error** ($\tau > 0.05$) | $< 0.0100$ ($1.00\%$) | 4 of 5 seeds pass; Seed 42 reaches $0.0131$ at $\text{Da}=100$ | **FAIL** |
| **Neumann BC RMS** ($\xi = 1$) | $< 0.0100$ ($1.00\%$) | 1 of 5 seeds passes; 4 seeds reach $0.0100 - 0.0184$ at $\text{Da}=1$ | **FAIL** |
| **Initial Condition RMS** ($\tau = 0$) | $< 0.0100$ ($1.00\%$) | All 5 seeds identically $0.0000$ (enforced by ansatz) | **PASS** |
| **Mass-Conservation Error** ($\tau > 0.05$) | $< 0.0100$ ($1.00\%$) | 2 of 5 seeds pass; 3 seeds reach $0.0105 - 0.0146$ | **FAIL** |
| **Independent Seed Replicates** | 100% pass rate across 5 seeds | 1 passed (`v5` seed 1234), 4 failed | **FAIL** |
| **Overall Family Verdict** | Strict pass across all replicates | **FAILED_VALIDATION** | **FAIL** |

**Deployment Impact**:
As strictly required by the project's pre-registration protocol, the PINN is **NOT certified for production deployment**. The validated SciPy Method-of-Lines solver (`solver="auto"` resolving to `"mol"`) remains the active default transport engine in `synthesis_planner/agents/tools/executor.py`.

---

## 2. Mathematical Corrections Implemented in v5

### 2.1 Complete Reconstructive Mass Balance
In earlier versions (v1–v4), the mass balance loss evaluated an incomplete shortcut on the interior residual integral without backpropagating gradients to the interface flux. In `v5`, the exact macroscopic conservation law was formulated directly on the complete reconstructed solution $u(\xi, \tau) = \phi(\xi, \tau) + v_\theta(\xi, \tau)$:
$$\frac{d}{d\tau} \int_0^1 u(\xi, \tau)\, d\xi = -u_\xi(0, \tau) - \text{Da} \int_0^1 u(\xi, \tau)\, d\xi$$

The balance defect is:
$$\mathcal{L}_{\text{balance}} = \mathbb{E}_{\tau, \text{Da}} \left[ \left( \frac{d M_u}{d\tau} - \left( -u_\xi(0, \tau) \right) + \text{Da}\, M_u \right)^2 \right]$$
where:
- $M_u(\tau, \text{Da}) = \int_0^1 u(\xi, \tau)\, d\xi$ is integrated via 64-point Clenshaw–Curtis quadrature.
- $\frac{d M_u}{d\tau}$ is computed via PyTorch autograd (`torch.autograd.grad(create_graph=True)`).
- The neural interface flux $-u_\xi(0, \tau) = -\phi_\xi(0, \tau) - \tau \partial_\xi N_\theta(0, \tau, \log_{10}\text{Da})$ retains its backward computational graph (`create_graph=True`), providing direct gradient penalization if the network's spatial derivative drifts at $\xi=0$.

### 2.2 Stratified Collocation Sampling
To properly resolve the sharp spatial boundary layer ($\delta \sim \text{Da}^{-1/2} = 0.1$ at $\text{Da}=100$), collocation points in $\xi$ are sampled 50% uniformly on $[0, 1]$ and 50% with quadratic clustering near the Dirichlet interface ($\xi = r^2, r \sim \mathcal{U}(0, 1)$).

### 2.3 Regularized Singularity Derivative
The analytical singularity function $\phi(\xi, \tau) = e^{-\text{Da}\,\tau} \operatorname{erfc}\left(\frac{\xi}{2\sqrt{\tau}}\right)$ exhibits infinite spatial derivative blowup as $(\xi, \tau) \to (0, 0)$. A numerical floor $\tau \ge 10^{-12}$ was enforced in $\partial_\xi \phi$, eliminating false $10^{14}$ gradient explosions during backpropagation.

---

## 3. Training Campaign Configuration

All models were trained on a dedicated NVIDIA GeForce RTX 5090 GPU under identical, frozen hyperparameters:

- **Network Architecture**: 5 hidden layers, 128 neurons per layer, SiLU activations (`n_params = 66,689`).
- **Input Space**: $(\xi, \tau, \log_{10}\text{Da}) \in [0, 1] \times [0, 1] \times [0, 2]$.
- **Ansatz**: $u(\xi, \tau) = \phi(\xi, \tau) + (1 - e^{-\text{Da}\,\tau})(1 - \xi) + \tau\,\xi\,(1 - \xi)\, N_\theta(\xi, \tau, \log_{10}\text{Da})$.
- **Loss Weights**: $\lambda_{\text{pde}} = 1.0$, $\lambda_{\text{bc}} = 1.0$, $\lambda_{\text{balance}} = 0.5$.
- **Collocation Batch**: $N_{\text{colloc}} = 8192$, $N_{\text{bc}} = 2048$, $N_{\text{balance}} = 512$, $N_{\text{quad}} = 64$.
- **Optimizer Phase 1**: Adam with initial $\text{lr} = 10^{-3}$, cosine decay, 20,000 iterations.
- **Optimizer Phase 2**: L-BFGS (strong Wolfe line search, history 50), max 1,500 iterations.
- **Seeds Tested**:
  1. `1234` (Model selection baseline)
  2. `98765` (Previous failing seed from v3 audit)
  3. `42` (Independent seed replicate 1)
  4. `2024` (Independent seed replicate 2)
  5. `777` (Independent seed replicate 3)

---

## 4. Multi-Seed Validation Results

### 4.1 Performance on Pre-Registered Evaluation Cases ($\text{Da} \in \{1, 3, 10, 30, 100\}$)

All metrics evaluated against the exact analytical eigenfunction series reference with truncation error $< 10^{-16}$. Values exceeding the $0.0100$ threshold are highlighted with **[FAIL]**.

#### Seed 1234 (`v5`) — **VALIDATED**
- Training Time: 362.5 s | Final Total Loss: $0.002072$

| $\text{Da}$ | Rel $L_2$ Error | Neumann BC RMS | IC RMS | Cons. Error ($\tau > 0.05$) | Flux Max Rel Error | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.005555 | 0.009580 | 0.000000 | 0.003722 | 0.012092 | **PASS** |
| **3.0** | 0.002111 | 0.005225 | 0.000000 | 0.001121 | 0.003542 | **PASS** |
| **10.0** | 0.003192 | 0.005519 | 0.000000 | 0.003121 | 0.007701 | **PASS** |
| **30.0** | 0.001585 | 0.002654 | 0.000000 | 0.002243 | 0.007798 | **PASS** |
| **100.0** | 0.001513 | 0.003052 | 0.000000 | 0.005707 | 0.002061 | **PASS** |

#### Seed 98765 (`v5_seed98765`) — **FAILED_VALIDATION**
- Training Time: 377.1 s | Final Total Loss: $0.002524$

| $\text{Da}$ | Rel $L_2$ Error | Neumann BC RMS | IC RMS | Cons. Error ($\tau > 0.05$) | Flux Max Rel Error | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.004553 | **0.018365 [FAIL]** | 0.000000 | 0.006268 | 0.026386 | **FAIL** |
| **3.0** | 0.004390 | 0.008873 | 0.000000 | 0.001998 | 0.006959 | **PASS** |
| **10.0** | 0.005712 | 0.007019 | 0.000000 | 0.003431 | 0.010113 | **PASS** |
| **30.0** | 0.005123 | 0.003248 | 0.000000 | 0.003638 | 0.009125 | **PASS** |
| **100.0** | 0.003498 | 0.001789 | 0.000000 | **0.014243 [FAIL]** | 0.013194 | **FAIL** |

#### Seed 42 (`v5_seed42`) — **FAILED_VALIDATION**
- Training Time: 358.2 s | Final Total Loss: $0.002421$

| $\text{Da}$ | Rel $L_2$ Error | Neumann BC RMS | IC RMS | Cons. Error ($\tau > 0.05$) | Flux Max Rel Error | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.008522 | **0.010042 [FAIL]** | 0.000000 | **0.010470 [FAIL]** | 0.012440 | **FAIL** |
| **3.0** | 0.001934 | 0.007076 | 0.000000 | 0.001721 | 0.006344 | **PASS** |
| **10.0** | 0.007474 | 0.003186 | 0.000000 | 0.002040 | 0.007141 | **PASS** |
| **30.0** | 0.006424 | 0.002444 | 0.000000 | 0.003476 | 0.012614 | **PASS** |
| **100.0** | **0.013091 [FAIL]** | 0.005795 | 0.000000 | 0.003641 | 0.009497 | **FAIL** |

#### Seed 2024 (`v5_seed2024`) — **FAILED_VALIDATION**
- Training Time: 357.3 s | Final Total Loss: $0.002505$

| $\text{Da}$ | Rel $L_2$ Error | Neumann BC RMS | IC RMS | Cons. Error ($\tau > 0.05$) | Flux Max Rel Error | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.005027 | **0.011838 [FAIL]** | 0.000000 | **0.014633 [FAIL]** | 0.025337 | **FAIL** |
| **3.0** | 0.003244 | 0.008975 | 0.000000 | 0.002805 | 0.005188 | **PASS** |
| **10.0** | 0.004423 | 0.006414 | 0.000000 | 0.003919 | 0.008725 | **PASS** |
| **30.0** | 0.003174 | 0.002329 | 0.000000 | 0.001764 | 0.022088 | **PASS** |
| **100.0** | 0.002623 | 0.005649 | 0.000000 | 0.004627 | 0.005490 | **PASS** |

#### Seed 777 (`v5_seed777`) — **FAILED_VALIDATION**
- Training Time: 358.3 s | Final Total Loss: $0.002365$

| $\text{Da}$ | Rel $L_2$ Error | Neumann BC RMS | IC RMS | Cons. Error ($\tau > 0.05$) | Flux Max Rel Error | Status |
|---|---|---|---|---|---|---|
| **1.0** | 0.008128 | **0.010289 [FAIL]** | 0.000000 | 0.008428 | 0.014997 | **FAIL** |
| **3.0** | 0.004022 | 0.005801 | 0.000000 | 0.005231 | 0.009578 | **PASS** |
| **10.0** | 0.003221 | 0.005704 | 0.000000 | 0.006433 | 0.006434 | **PASS** |
| **30.0** | 0.003303 | 0.002761 | 0.000000 | 0.002399 | 0.005870 | **PASS** |
| **100.0** | 0.001577 | 0.003112 | 0.000000 | 0.006400 | 0.001722 | **PASS** |

---

### 4.2 Interpolation Accuracy on Unsampled Intermediate $\text{Da}$ Values ($\text{Da} \in \{2, 5, 20, 50\}$)

Evaluation on unseen $\text{Da}$ values demonstrates that when a seed passes in-range tests (e.g. Seed 1234), its interpolation across continuous parameter space is smooth and consistently $< 0.006$:

| Seed | $\text{Da} = 2$ ($L_2$ / Cons) | $\text{Da} = 5$ ($L_2$ / Cons) | $\text{Da} = 20$ ($L_2$ / Cons) | $\text{Da} = 50$ ($L_2$ / Cons) | Unsampled Verdict |
|---|---|---|---|---|---|
| **1234** | 0.0019 / 0.0025 | 0.0024 / 0.0010 | 0.0024 / 0.0012 | 0.0016 / 0.0030 | **PASS** (all $< 0.003$) |
| **98765** | 0.0052 / 0.0056 | 0.0027 / 0.0080 | 0.0065 / 0.0049 | 0.0033 / 0.0037 | **PASS** (all $< 0.008$) |
| **42** | 0.0020 / 0.0025 | 0.0026 / 0.0063 | 0.0091 / 0.0027 | 0.0062 / 0.0037 | **PASS** (all $< 0.009$) |
| **2024** | 0.0046 / 0.0089 | 0.0028 / 0.0053 | 0.0035 / 0.0017 | 0.0026 / 0.0015 | **PASS** (all $< 0.009$) |
| **777** | 0.0032 / 0.0074 | 0.0029 / 0.0060 | 0.0038 / 0.0024 | 0.0018 / 0.0029 | **PASS** (all $< 0.008$) |

---

### 4.3 Extrapolation to Out-of-Range Damköhler Numbers

Models evaluated on $\text{Da} = 0.3$ and $\text{Da} = 300.0$ show severe degradation:
- At $\text{Da} = 0.3$: $L_2$ error reaches $0.082 - 0.107$, conservation error reaches $0.115 - 0.242$.
- At $\text{Da} = 300.0$: $L_2$ error reaches $0.006 - 0.034$, conservation error reaches $0.173 - 0.772$.
This confirms that PINN accuracy is strictly confined to the trained interpolation regime $[1, 100]$.

---

## 5. Physical & Numerical Diagnosis of Seed Failures

The failure of 4 out of 5 seeds to universally satisfy all four pre-registered metrics under identical loss weights reveals three intrinsic characteristics of physics-informed neural network optimization:

1. **Non-Convex Multi-Objective Optimization Landscape**:
   The PINN loss comprises three competing physical terms:
   $$\mathcal{L}(\theta) = \lambda_{\text{pde}}\mathcal{L}_{\text{pde}} + \lambda_{\text{bc}}\mathcal{L}_{\text{bc}} + \lambda_{\text{balance}}\mathcal{L}_{\text{balance}}$$
   Because the loss landscape contains countless local minima with near-identical aggregate loss values ($\sim 0.0020 - 0.0025$), gradient descent settles into different Pareto trade-offs depending on random weight initialization.

2. **The $\text{Da}=1$ Neumann Boundary Condition Bottleneck**:
   At low $\text{Da} = 1$, the penetration depth reaches $\xi = 1$ very early in the simulation ($\tau < 0.2$), meaning non-zero flux reaches the rear wall. The zero-gradient condition $\partial_\xi u(1, \tau) = 0$ requires the neural network to actively bend the profile horizontally against the interior diffusion gradient. In seeds 98765, 42, 2024, and 777, the back-wall RMS slope errors rested between $0.0100$ and $0.0184$.

3. **The $\text{Da}=100$ Boundary Layer & Conservation Trade-off**:
   At $\text{Da} = 100$, the profile drops sharply within a narrow layer of thickness $\delta \sim 0.1$. Accurately capturing both the interior decay rate ($L_2$) and the time integral of surface mass influx ($\int_0^\tau \text{flux}\, d\tau'$) requires micro-precision on the derivative at $\xi = 0$. When the model balances the two, small residual discrepancies accumulate into an integrated conservation defect of $0.0142$ (seed 98765) or an $L_2$ error of $0.0131$ (seed 42).

---

## 6. Computational Efficiency Comparison

| Method | Discretization / Model | Compute Hardware | Setup / Training Time | Evaluation Time per Field | Conservation Error | L2 Error ($\text{Da}=100$) |
|---|---|---|---|---|---|---|
| **Analytical Series** | 200 eigenmodes | CPU (single core) | 0 s (closed-form) | **2.2 ms** | $< 10^{-16}$ | Exact ($0.0$) |
| **SciPy MOL (BDF)** | $N_x = 400$ FD + BDF | CPU (single core) | 0 s (direct solve) | **40 ms** | $1.8 \times 10^{-7}$ | $2.0 \times 10^{-5}$ |
| **FiPy FVM** | $N_x = 400$ Implicit Euler | CPU (single core) | 0 s (direct solve) | **29 s** | $1.0 \times 10^{-11}$ | $6.6 \times 10^{-5}$ |
| **PINN (v5)** | 5-layer MLP (66.7k params) | NVIDIA RTX 5090 GPU | **362 s** per seed | **1.5 ms** | $5.7 \times 10^{-3}$ | $1.5 \times 10^{-3}$ |

### Amortization Analysis:
- Comparing the PINN inference time ($1.5\text{ ms}$) against the SciPy Method-of-Lines solver ($40\text{ ms}$ on CPU):
  $$\Delta t = 40\text{ ms} - 1.5\text{ ms} = 38.5\text{ ms savings per evaluation}$$
- Amortizing a single 360-second GPU training run requires:
  $$\frac{360\text{ s}}{0.0385\text{ s}} \approx 9,350\text{ evaluations}$$
- In real solid-state synthesis route planning, each route evaluation requires only $1 - 5$ transport solves. Thus, the PINN provides **no computational advantage**, while introducing significant stochastic initialization risk and GPU hardware requirements.

---

## 7. Conclusions & Final System Status

1. **Definitive Verdict**: The reaction–diffusion PINN family (`v5`) is rated **`FAILED_VALIDATION`** according to pre-registered rules requiring all independent replicates to pass.
2. **Production Routing**: The synthesis planner agent layer (`evaluate_transport` in `synthesis_planner/agents/tools/executor.py`) correctly detects that no PINN family has achieved unconditional `VALIDATED` status and routes all transport calls to the validated SciPy Method-of-Lines solver.
3. **Artifact Integrity**: All 5 trained checkpoints (`checkpoints/pinn_reaction_diffusion/v5*`), training histories, loss curves, and verification summaries (`reports/validation/pinn_campaign_v5_summary.json`) are fully saved and bit-reproducible.

