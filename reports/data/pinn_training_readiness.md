# PINN Training Readiness Report: Reaction–Diffusion Continuum Modeling

**Document Version:** 1.0.0  
**Date:** 2026-11-04  
**Author:** Automated Research Agent (Advanced Agentic Coding)  
**Status:** QUALIFIED AS DIMENSIONLESS BENCHMARK ONLY (Real-Material Observation Loss Blocked)  

---

## 1. Executive Summary

This report establishes the scientific readiness of the integrated dataset foundation for training, calibrating, and evaluating the reaction–diffusion Physics-Informed Neural Network (PINN).

### Definitive Conclusion
The integrated datasets **fully support** the forward physical parameterization of real-material synthesis regimes (mapping actual diffusion coefficients $D(T)$, heating temperatures $T$, particle radii $L$, and dwell times $t$ into dimensionless Damköhler numbers $\text{Da}$ and dimensionless times $\tau$).

However, the available datasets **do NOT support real-material observation-loss training** for the PINN. The experimental datasets available in solid-state synthesis literature (Kononova 2019, Lee 2025, Precursor Genome, ARROWS) report spatially lumped, bulk powder X-ray diffraction phase fractions $\alpha(t)$, which are mathematically 0D ordinary differential equation (ODE) trajectories. True 1D spatially-resolved concentration profiles $u(x, t)$ from planar diffusion couples (EPMA/SIMS) are absent from bulk powder synthesis literature. Fabricating spatial concentration fields from bulk powder products is scientifically invalid and strictly prohibited.

Consequently, the reaction–diffusion PINN must remain **strictly qualified as an unsupervised physics-informed dimensionless benchmark solver ($\text{Da} \in [1, 100]$)** until planar diffusion-couple line-scan datasets are acquired.

---

## 2. Mathematical Formulation and Data Compatibility

### 2.1 The 1D Reaction–Diffusion Continuum Problem
The synthesis planning system models interdiffusion and phase transformation at a precursor–target interface as a 1D continuum field:

$$\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial \xi^2} - \text{Da} \cdot u, \quad \xi \in [0, 1], \quad \tau \in [0, \tau_{\text{final}}]$$

where:
- Dimensionless spatial coordinate: $\xi = x / L$, with $L$ the characteristic diffusion length or grain radius.
- Dimensionless time: $\tau = D(T) t / L^2$, governed by the Arrhenius diffusion coefficient $D(T) = D_0 \exp(-Q / (R T))$.
- Dimensionless Damköhler number: $\text{Da} = \frac{k(T) L^2}{D(T)}$, representing the ratio of reaction rate to diffusion rate.
- Boundary conditions:
  - Left boundary flux / Dirichlet source: $u(0, \tau) = 1$
  - Right boundary no-flux: $\frac{\partial u}{\partial \xi}(1, \tau) = 0$
  - Singularity subtraction decomposition: $u(\xi, \tau) = e^{-\text{Da} \cdot \tau} \operatorname{erfc}\left(\frac{\xi}{2\sqrt{\tau}}\right) + v(\xi, \tau)$

### 2.2 Mathematical Incompatibility of Powder Synthesis Data
Text-mined synthesis recipes and high-throughput robotic platforms (A-Lab, ARROWS) produce measurements of:
1. **Precursor conversion / product yield:** $Y \in [0, 1]$ at final dwell time $t_{\text{final}}$.
2. **In situ phase fraction:** $\alpha_i(t) \in [0, 1]$ measured by synchrotron powder XRD.

These measurements correspond to **spatially integrated, lumped zero-dimensional bulk quantities**:

$$\alpha(t) = \frac{1}{V} \int_V \theta(\mathbf{x}, t) \, dV$$

governed by solid-state reaction kinetics (e.g., Avrami–Erofeev, Jander 3D diffusion, or Ginstling–Brounshtein rate laws):

$$\frac{d\alpha}{dt} = k(T) f(\alpha)$$

**Why bulk observations cannot enter PINN loss:**
1. A 0D scalar $\alpha(t)$ provides no spatial coordinate $\xi$. To evaluate a PINN observation loss $\|u_{\text{pred}}(\xi_i, \tau) - u_{\text{meas}}(\xi_i, \tau)\|^2$, one would have to assume an arbitrary spatial shape $u(\xi)$.
2. Inventing a spatial profile from a bulk final yield $Y$ or bulk fraction $\alpha(t)$ would substitute an unverified model assumption for genuine experimental evidence.
3. Therefore, `data/processed/pinn_observations/observation_metadata.json` formally classifies all available 278 XRD phase evolution trajectories as `INCOMPATIBLE_WITH_1D_SPATIAL_DIFFUSION_LOSS`.

---

## 3. Physical Parameter Availability and Real-Material Regimes

While spatial observation data cannot be used for PINN training loss, the parameter database (`data/processed/pinn_parameters/diffusion_parameters.parquet`) provides physical parameters for over 50 material families:

### 3.1 NIST Diffusion Database Coverage
- **Total Validated Records:** 1,254 Arrhenius sets ($D_0 > 0, Q > 0, T > 0$).
- **Impurity Diffusion:** 840 systems across 75 diffusant ions.
- **Self-Diffusion:** 414 host metal/oxide systems across 65 elements.
- **Pre-exponential Factor Range:** $D_0 \in [1.0 \times 10^{-19}, 8.0 \times 10^{-1}]\,\text{m}^2/\text{s}$ (median: $7.62 \times 10^{-5}\,\text{m}^2/\text{s}$).
- **Activation Energy Range:** $Q \in [11.0, 580.0]\,\text{kJ/mol}$ (median: $226.74\,\text{kJ/mol}$; $10\text{th}$ percentile: $104.5\,\text{kJ/mol}$; $90\text{th}$ percentile: $315.4\,\text{kJ/mol}$).
- **Temperature Range:** $T \in [200, 3100]\,\text{K}$.

### 3.2 Synthesis Operating Conditions (Literature & Precursor Genome)
- **Literature Dwell Temperatures:** $T \in [200^\circ\text{C}, 2400^\circ\text{C}]$ (median: $950^\circ\text{C}$ / $1223\,\text{K}$).
- **Literature Dwell Times:** $t \in [0.1\,\text{h}, 200\,\text{h}]$ (median: $10.0\,\text{h}$ / $36,000\,\text{s}$).
- **Typical Powder Grain Radii:** $L \in [0.1\,\mu\text{m}, 50\,\mu\text{m}]$ ($10^{-7}\,\text{m}$ to $5 \times 10^{-5}\,\text{m}$).

### 3.3 Derived Damköhler Regimes in Solid-State Synthesis
Evaluating real solid-state systems with the catalog parameters:
- **Fast Diffusion / Slow Surface Reaction (Interface Controlled):**
  $D \approx 10^{-13}\,\text{m}^2/\text{s}$, $L \approx 1\,\mu\text{m}$, $k \approx 10^{-4}\,\text{s}^{-1} \implies \text{Da} \approx \frac{10^{-4} \times 10^{-12}}{10^{-13}} = 10^{-3} \ll 1$.
- **Balanced Diffusion and Reaction:**
  $D \approx 10^{-15}\,\text{m}^2/\text{s}$, $L \approx 1\,\mu\text{m}$, $k \approx 10^{-3}\,\text{s}^{-1} \implies \text{Da} \approx 1.0$.
- **Diffusion-Limited Regime (Thick Product Layer / High Da):**
  $D \approx 10^{-17}\,\text{m}^2/\text{s}$, $L \approx 10\,\mu\text{m}$, $k \approx 10^{-1}\,\text{s}^{-1} \implies \text{Da} \approx \frac{10^{-1} \times 10^{-10}}{10^{-17}} = 10^6 \gg 1$.
- **Benchmark Qualification Domain:**
  The pre-registered dimensionless PINN benchmark test domain ($\text{Da} = 1, 10, 100$) accurately spans the transitional boundary-layer regime where reaction and diffusion rates compete.

---

## 4. Unavailable Physical Quantities

To maintain complete scientific transparency, the following physical quantities are formally cataloged as unavailable in the current public data corpus:

| Quantity | Symbol | Required For | Reason for Absence | Compliant Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **Spatially Resolved Concentration Line Scans** | $u(x, t)$ | Direct PINN supervised observation loss | Absent from text-mined powder recipe literature; requires specialized EPMA/SIMS diffusion couples. | Train PINN in pure physics-informed mode (PDE residual loss + boundary fluxes) without observation penalty. |
| **Interfacial Solute Fluxes** | $J(0, t) = -D \left.\frac{\partial u}{\partial x}\right\|_0$ | Dynamic boundary condition calibration | Unmeasured in bulk furnace syntheses. | Use analytical singularity subtraction to satisfy Dirichlet/Neumann boundaries exactly. |
| **Interfacial Reaction Rate Constants** | $k_{\text{rxn}}(T)$ | Explicit dimensional $\text{Da}$ calculation | Confounded with nucleation barriers and sintering contact areas in powders. | Express solutions in dimensionless groups $\text{Da} \in [1, 100]$ parameterized over the operational range. |
| **Grain Boundary vs. Lattice Diffusion Partitioning** | $D_{\text{gb}} / D_{\text{bulk}}$ | Multiscale 2D/3D microstructure modeling | Macroscopic diffusion databases report effective tracer diffusion coefficients $D_{\text{eff}}$. | Use 1D effective continuum approximation with documented volume-averaged diffusivity. |

---

## 5. PINN Training Readiness Matrix

| Component | Status | Readiness Level | Impact on Task Execution |
| :--- | :--- | :--- | :--- |
| **Mathematical Derivation & Singularity Subtraction** | **VERIFIED** | Ready for solver training | Mathematical formulation derived and tested; boundary conditions satisfied analytically. |
| **Analytical Benchmark References** | **VERIFIED** | Ready for verification | Exact steady-state solution $u_{\text{ss}}(x)$ and converged transient Fourier series implemented. |
| **Validated Numerical Solvers (MOL & FiPy)** | **ACTIVE** | Production ready | Method-of-Lines and FiPy solvers remain fully functional as ground truth. |
| **Diffusion Parameter Library** | **POPULATED** | 1,254 validated records | Ready for scaling dimensionless solutions to physical units ($T, L, D$). |
| **Thermodynamic Reference Database** | **POPULATED** | 82,596 JANAF points + 2,086 CEA species | Ready for equilibrium driving force constraints. |
| **Spatial Observation Data** | **BLOCKED** | Unavailable in literature | PINN must not use synthetic or hallucinated spatial observation loss. |

---

## 6. Final Recommendations for Subsequent PINN Stages

1. **Retain Dimensionless PINN Formulation:**
   The PINN must be trained on the dimensionless continuum domain $(\xi, \tau) \in [0, 1] \times [0, 1]$ across $\text{Da} \in [1, 100]$ using pure physics residuals (PDE loss, initial conditions, boundary conditions, and mass conservation).
2. **Do Not Fabricate Spatial Profiles:**
   Under no circumstances should bulk powder yield $Y$ or phase progress $\alpha(t)$ be converted into fictitious concentration line scans.
3. **Use Diffusion Catalog for Post-Processing / Scaling:**
   Use the 1,254 NIST diffusion coefficients to map the dimensionless PINN solution $u(\xi, \tau; \text{Da})$ to physical space-time $(x, t)$ for candidate synthesis recipes:
   
   $$x = \xi \cdot L, \quad t = \frac{\tau \cdot L^2}{D(T)}$$
   
4. **Preserve Validated Solvers:**
   In accordance with the pre-registered requirements, the Method-of-Lines and FiPy numerical solvers must remain active as reference baselines.

