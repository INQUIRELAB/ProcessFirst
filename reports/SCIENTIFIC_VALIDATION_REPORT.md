# Scientific validation report

Every number below is read from an artifact produced in this workspace (path given per section).
Tolerances were fixed before the corresponding runs and were not changed afterwards.
Status labels: VALIDATED / LIMITED_DOMAIN / FAILED_VALIDATION.

## 1. Thermochemistry (NIST-JANAF) — VALIDATED within JANAF coverage, LIMITED_DOMAIN overall
Artifact: `reports/validation/thermo_validation.json` (`synplan validate-thermo`).

| Check | Result | Criterion |
|---|---|---|
| Internal consistency ΔfG = ΔfH − TΔfS, 2,998 table/temperature checks | median 3.2e-4 kJ/mol, p99 0.032, max 0.999 | ≤ 1 kJ/mol; 56 tables above it are quarantined and never used |
| Interpolation error (spacing doubled, ~200 K) over 17,690 points | median 0.038 kJ/mol, p99 4.8, max 30.5 | reported; at native spacing ≈ ¼ of these values |
| CaCO3 = CaO + CO2: analytic K(T) vs Gibbs minimiser, 900–1300 K | relative agreement ~1e-14 | exact (same data) |
| Gibbs minimiser vs Cantera on four multi-species gas/condensed systems | agreement to ≤ 4e-9 in mole numbers | independent implementation |
| Redox couples Fe/FeO, Cu2O/CuO, Co/CoO at 1273 K: reaction path vs predominance path | |Δlog10 pO2| ≤ 2e-15 | internal consistency |
| Ni/NiO | `missing_data` (no NiO table in the loaded set) | reported, not substituted |
| Pyrite upper stability FeS2 = FeS + ½ S2 at pS2 = 1 bar | 1022.4 K vs 1016.2 K (Kullerud & Yoder 1959) | |error| ≤ 30 K: **passed** (6.2 K) |
| LP closed-system assemblage bounds vs Gibbs minimiser (Fe–S, Pb–Fe–S, Cu–O) | minimiser value inside LP bounds in all 3; relative difference ≤ 1.2e-15 where potentials are determined | containment of the exact value |

Coverage (see BLOCKERS_AND_LIMITATIONS.md §2): 47 elements of Z = 1–94 have no table; only 1.4 % of chrono-test
targets are tabulated. Outside coverage the checks return `unknown`/`missing_data`; no estimates are substituted
and no DFT (0 K) energies are mixed into ΔG(T).

## 2. Reaction–diffusion solvers — VALIDATED
Artifact: `reports/validation/pde_convergence.json` (`synplan validate-pde`). Problem: dimensionless 1-D slab,
∂u/∂τ = ∂²u/∂ξ² − Da·u, u(0,τ) = 1, ∂u/∂ξ(1,τ) = 0, u(ξ,0) = 0, compared with the exact series solution for
τ > 0.05 (the initial corner singularity is excluded from the order estimate; full-window errors are also stored).

Observed orders (successive grid/step halvings):

| Da | MOL (FD + BDF) space | FiPy space, raw (dt = 2e-5) | FiPy space, Richardson in time | FiPy time vs exact (nx = 400) | FiPy time, self-convergence |
|---|---|---|---|---|---|
| 1 | 2.00 2.00 2.00 2.00 | 1.86 1.52 0.88 0.32 | 2.00 2.00 2.00 2.00 | 0.99 0.99 1.00 1.00 | 0.99 1.00 1.00 1.00 |
| 10 | 1.96 1.98 1.99 1.99 | 1.99 1.96 1.81 1.11 | 2.00 2.00 2.00 2.00 | 0.99 1.00 1.00 1.00 | 0.99 1.00 1.00 1.00 |
| 100 | 1.86 1.93 1.96 1.98 | 1.96 1.99 2.00 2.00 | 1.96 1.99 2.00 2.00 | 1.32 0.61 0.16 0.04 | 1.59 1.36 1.20 1.11 |

Interpretation:
* Both independent discretisations reach their formal orders (2 in space; 1 in time for implicit Euler).
* The raw FiPy spatial orders decay at Da = 1, 10 because the fixed-dt time error becomes the floor on fine
  grids; Richardson extrapolation in time removes it and recovers order 2.00.
* Symmetrically, at Da = 100 the temporal error against the exact solution saturates at the nx = 400 spatial error
  (6.7e-5 vs FiPy spatial error 6.6e-5). Self-convergence against a Richardson-in-time reference on the same
  grid removes the spatial error; the orders approach 1 from above (the coarsest step equals the reaction time 1/Da).
* Finest-grid errors (τ > 0.05): MOL nx = 400: 4.7e-7 (Da 1), 2.1e-6 (Da 10), 1.8e-5 (Da 100).

## 3. Physics-informed neural network surrogate — FAILED_VALIDATION
Artifacts: `reports/validation/pinn_campaign_v6_summary.json`, `reports/validation/pinn_boundary_constrained_training.md`, `reports/validation/pinn_regime_summary.json`, `reports/validation/pinn_regime_boundary_continuity.json`, `reports/validation/pinn_regime_specialization.md`, `reports/validation/pinn_verification_{v1,v2,v3,v3_seed2,v4,v4_seed2,v5,v5_seed98765,v5_seed42,v5_seed2024,v5_seed777,v6,v6_seed98765,v6_seed42,v6_seed2024,v6_seed777}.json` (`synplan validate-pinn`).
Rule (unchanged for all variants): for every in-range Da ∈ {1, 3, 10, 30, 100}, relative L2 error, Neumann-BC RMS,
initial-condition RMS and conservation error (τ > 0.05) must each be < 1e-2. A variant is usable by the tools only if
it **and every independent-seed replicate** passes (`SEED_REPLICATES`).

| Variant | max L2 | max conservation | Verdict |
|---|---|---|---|
| v1 (baseline) | 0.0063 | 0.0296 (Da 100) | FAILED_VALIDATION |
| v2 (residual weighting, longer training) | 0.0170 | 0.0356 | FAILED_VALIDATION |
| v3 (global balance-law residual), seed 1234 | 0.0031 | 0.0049 | passes |
| v3, seed 98765 (replicate) | 0.0069 | 0.0184 (Da 100) | fails |
| v4 (calibrated balance/BC weights), seed 1234 | 0.0105 (Da 100) | 0.0040 | fails |
| v4, seed 98765 (replicate) | 0.0071 | 0.0092 (Da 1) | passes |
| v5 (complete reconstructive balance, stratified colloc), seed 1234 | 0.0056 (Da 1) | 0.0057 (Da 100) | passes (all Da; L2 ≤ 0.0056, BC ≤ 0.0096, Cons ≤ 0.0057) |
| v5, seed 98765 (replicate) | 0.0057 (Da 10) | 0.0142 (Da 100) | fails (BC 0.0184 at Da 1; Cons 0.0142 at Da 100) |
| v5, seed 42 (replicate) | 0.0131 (Da 100) | 0.0105 (Da 1) | fails (L2 0.0131 at Da 100; BC 0.0100, Cons 0.0105 at Da 1) |
| v5, seed 2024 (replicate) | 0.0050 (Da 1) | 0.0146 (Da 1) | fails (BC 0.0118 at Da 1; Cons 0.0146 at Da 1) |
| v5, seed 777 (replicate) | 0.0081 (Da 1) | 0.0084 (Da 1) | fails (BC 0.0103 at Da 1) |
| v6 (exact Dirichlet/Neumann/IC ansatz, λ_bc=0), seed 1234 | 0.0097 (Da 100) | 0.0088 (Da 1) | passes (all Da; BC ≡ 0.0, IC ≡ 0.0, L2 ≤ 0.0097, Cons ≤ 0.0088) |
| v6, seed 98765 (replicate) | 0.0172 (Da 100) | 0.0205 (Da 1) | fails (BC ≡ 0.0; Cons 0.0205 at Da 1; L2 0.0172 at Da 100) |
| v6, seed 42 (replicate) | 0.0101 (Da 30) | 0.0168 (Da 100) | fails (BC ≡ 0.0; Cons 0.0138 at Da 1, 0.0168 at Da 100; L2 0.0101 at Da 30) |
| v6, seed 2024 (replicate) | 0.0310 (Da 100) | 0.0522 (Da 100) | fails (BC ≡ 0.0; Cons 0.0249 at Da 1, 0.0522 at Da 100; L2 0.0310 at Da 100) |
| v6, seed 777 (replicate) | 0.0224 (Da 100) | 0.0117 (Da 1) | fails (BC ≡ 0.0; Cons 0.0117 at Da 1; L2 0.0224 at Da 100) |
| Option B (Regime-Specialized: PINN-L [1,10], PINN-M [10,30], PINN-H [30,100]) | 0.0209 (Da 100, H) | 0.0144 (Da 100, H) | FAILED_VALIDATION (M and H fail; boundary jumps 1.4–3.0 %) |

In Option B, three independent neural networks (200,067 total parameters; 3× memory) were trained across
contiguous sub-regimes on the RTX 5090 GPU (total compute ~6,500 s; 3.2× more than monolithic v6).
While PINN-L passed validation (L2 ≤ 0.0072, Cons ≤ 0.0099), PINN-M failed at Da = 30 (L2 = 0.0116–0.0130 > 0.0100),
and PINN-H failed across its domain (L2 = 0.0128–0.0209, Cons = 0.0141–0.0144).
Furthermore, independently trained adjacent networks exhibit severe non-physical boundary discontinuities:
at Da = 10, concentration disparity is 0.78–1.27 % and flux disparity is 1.65–1.69 %;
at Da = 30, concentration disparity is 1.38–2.60 % and flux disparity is 2.55–2.97 %.
Domain specialization fails to solve multi-seed failure while adding boundary artifacts and compute burden.
Because not every replicate passes all pre-registered criteria, the PINN family remains **FAILED_VALIDATION**,
and `evaluate_transport` continues to use the validated SciPy Method-of-Lines solver (`solver="auto"` resolving to `"mol"`).

In v6, Dirichlet, Neumann, and initial conditions were analytically satisfied by construction:
u(ξ, τ) = φ(ξ, τ) + (1 − e^{−Da τ})u_s(ξ) + ½ ξ² [−φ_ξ(1, τ)] + τ η(ξ) N_θ(η(ξ), τ, log10 Da) with η(ξ) = ξ(2 − ξ).
The Neumann boundary condition is satisfied to numerical precision (RMS = 0.000000 across all seeds and all Da),
completely eliminating the boundary condition failure mode that affected v3, v4, and v5.
On the baseline seed 1234, all pre-registered criteria passed across all in-range and intermediate Da values.
However, during independent multi-seed replication across four unselected random seeds (98765, 42, 2024, 777),
every replicate failed the strict 0.0100 criterion on either relative L2 error (0.0101–0.0310) or mass-conservation
error (0.0117–0.0522) at the parameter extremes (Da = 1 and Da = 100).
Because not every replicate passes all pre-registered criteria, the PINN family remains **FAILED_VALIDATION**,
and `evaluate_transport` continues to use the validated SciPy Method-of-Lines solver (`solver="auto"` resolving to `"mol"`).
Out-of-range errors (Da = 0.3, 300) reach 0.028–0.814, confirming the surrogate cannot generalize outside its domain.
Reload of every checkpoint is bit-identical (max |Δ| = 0).

Computational benchmark (Da = 100, 1D slab):
* Analytical eigenfunction series: 2.2 ms (truncation error < 1e-16).
* SciPy Method-of-Lines (BDF, nx = 400): 40 ms on CPU, L2 error 2.0e-5, flux balance 1.8e-7. Zero training required.
* FiPy Finite Volume (Implicit Euler, nx = 400): 29 s, exact discrete balance 1e-11.
* PINN (v6): 388–405 s offline training per seed on NVIDIA RTX 5090 GPU (total campaign 2029.5 s / 33.8 min); 1.5 ms GPU inference per field.
Amortization break-even requires > 9,500 evaluations per seed. For solid-state synthesis planning (1–5 transport calls per route),
the PINN provides no practical computational advantage over SciPy MOL, while adding hardware dependencies and seed fragility.

## 4. Agent-layer physics guard — VALIDATED by tests
Unit tests (`synthesis_planner/tests/test_executor_guard.py`, all passing):
* A recommendation is blocked until thermodynamics, volatility and redox checks exist **for the current temperature
  program** (stale checks are blocked).
* Gas reactants must be supplied by the atmosphere/containment (Fe → Fe2O3 is blocked in an evacuated ampoule but
  allowed in air); guaranteed (lower-bound) volatile losses are removed from the inventory before the stoichiometric check.
* Failed checks block; `warn`/`unknown` checks must be named in `key_risks`.
* Data gaps are recorded as `unknown`, not as "not evaluated": volatility for a Bi inventory (no JANAF Bi phases)
  is `unknown` and must be acknowledged; the guard cannot be bypassed by disabling a tool.

## 5. Statistical experts — calibration
Artifacts: `reports/ml/conditions_*.json`, `reports/ml/impurity_*.json`.
* Condition quantile models: split-conformal calibration on the validation split (independent of fitting and of
  early stopping) restores nominal 80 % coverage in distribution (chrono_A test: 0.798 max-T, 0.836 first-T,
  0.849 log-time; uncalibrated 0.682 / 0.670 / 0.733) — **VALIDATED in distribution**. On `sulfide_ood` coverage
  remains 0.651 / 0.714 (n = 43 / 35) — **LIMITED_DOMAIN**.
* Impurity classifier: isotonic calibration; ECE 0.017 (chrono), 0.029 (chemsys), 0.040 (sulfide_ood) — calibrated
  but weakly discriminative (AUC 0.62–0.68).

## 6. What is not validated
* No route has been tested experimentally; "admissible" (passes the physics guard) and literature agreement are the
  only route-level metrics.
* Kinetic parameters (D0, Ea) are never invented: `evaluate_kinetics` requires user/literature values, and the
  integral and ODE solutions are cross-checked per call (`verification_max_abs_diff_vs_ode`).
