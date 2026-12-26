# Blockers and limitations

Every item below was observed in this workspace; numbers come from the referenced artifacts.
Status labels: IMPLEMENTED / TRAINED / VALIDATED / LIMITED_DOMAIN / BLOCKED / FAILED_VALIDATION.

## 1. Hard blockers (require something only the user can provide)

| Blocker | Effect | Status / Resolution |
|---|---|---|
| `MP_API_KEY` is provided | Dataset D (Materials Project) **UNBLOCKED & INTEGRATED**. User provided active API key. Live MPRester verified; persistent SQLite cache created at `data/interim/mp_cache/mp_cache.sqlite` (pre-seeded with 1,852 records). `MPClient` queries 0 K DFT ground state (Ehull, ΔHf, ΔHrxn) when JANAF lacks coverage. | **RESOLVED**: Live connection active, exported to `.env`, `paths.py`, `synrun`, and `~/.bashrc`. |
| User graph-conditioned precursor model (dataset G) absent | **BLOCKED**. `UserGraphModelAdapter` raises with the list of required artifacts; the planner uses the element-selector model instead. | Place the checkpoint, its config and its featuriser in `checkpoints/user_graph_model/`. |
| No Slurm on this machine | `scripts/slurm/*.sbatch` are written and syntax-checked but **not executed**. All runs used `synplan` on one RTX 5090. | A Slurm cluster with a CUDA GPU (≥ 32 GB for bf16 LoRA on the 9B model). |
| No prospective experiments | No predicted route has been tested in a laboratory. Every recommendation is labelled `PREDICTION_REQUIRES_HUMAN_REVIEW`; the system never controls equipment. | Experimental validation by the user. |

## 2. Physics coverage limits (LIMITED_DOMAIN)

Thermodynamic, volatility and redox checks historically used only NIST-JANAF (dataset E) because finite-temperature
data must not be mixed with 0 K DFT energies. Coverage facts (`.scratch/janaf_coverage.py` on the loaded database):

* 1,561 usable tables; 56 quarantined for internal inconsistency (ΔfG ≠ ΔfH − TΔfS by > 1 kJ/mol) or known errors.
* **47 of the elements Z = 1–94 have no usable table at all**: Sc, Ge, As, Se, Y, Tc, Ru, Rh, Pd, Ag, Cd, In,
  Sn, Sb, Te, all lanthanides (La–Lu), Re, Os, Ir, Pt, Au, Tl, Bi, Po, At, Fr, Ra, Ac, Th, Pa, U, Np, Pu.
* Condensed binary oxides exist for only 27 elements and condensed binary sulfides for only 16.
* Of 8,194 unique chrono-test targets, **118 (1.4 %) are themselves tabulated** in JANAF.

**Resolution with Materials Project Ground-State Integration:**
To overcome the 1.4% JANAF coverage bottleneck without corrupting finite-T thermodynamics, `MPClient` was integrated
into `ToolExecutor` (`evaluate_thermodynamics` and `evaluate_competing_phases`). When finite-T JANAF data are unavailable,
the executor queries Materials Project 0 K DFT ground state to retrieve the target's energy above the convex hull ($E_{\text{hull}}$)
and compute $\Delta H_{\text{rxn}}(0\text{ K DFT})$. This provides rigorous thermodynamic grounding across multinary chemical
systems, replacing arbitrary `unknown` verdicts with physical DFT ground-state verification. Finite-T JANAF tables remain
the primary authority for high-temperature gas-phase equilibria and volatility bounds.

Other physics-model limits:
* Target phases not in JANAF are represented by the equilibrium assemblage of tabulated phases with the same
  composition; vapour pressures are then upper bounds for cation vapour if the target is stable relative to that assemblage.
* Volatility loss bounds are transport-limited (Hertz–Knudsen–Langmuir, carrier-gas saturation, sealed-ampoule
  inventory) upper/lower bounds, not predicted mass losses. Static-air HKL is a loose upper bound.
* Thermodynamics refuses balanced reactions that require gases outside the caller-allowed by-product list
  (default O2, CO2, H2O, SO2, N2, NH3, H2S, S2), e.g. reactions consuming Cl2; such routes are not admissible.
* Kinetics/transport: 1-D slab, first-order consumption, fixed surface concentration (dimensionless Da).

## 3. Validation failures and caveats

| Component | Status | Detail |
|---|---|---|
| Reaction–diffusion PINN v1, v2 | FAILED_VALIDATION | conservation error at Da = 100 above the 1 % rule (v1: 0.0296). |
| PINN v3 (balance-law residual) | **FAILED_VALIDATION (seed-dependent)** | seed 1234 passes every in-range criterion (max L2 0.0031, max conservation 0.0049), but an independent seed (98765) fails conservation at Da = 100 (0.0184 > 0.01). The verdict rule is unchanged; tools only use a PINN whose *every* seed replicate passes (`SEED_REPLICATES` in `evaluation/pinn_verification.py`), so tools use the MOL/FiPy solvers. |
| Condition intervals, out-of-distribution | LIMITED_DOMAIN | split-conformal calibration restores ~80 % coverage in distribution (chrono_A: 0.798 / 0.836 / 0.849) but not on `sulfide_ood` (0.651 / 0.714, n = 43 / 35): exchangeability does not hold across chemistries. |
| Atmosphere classifier | LIMITED_DOMAIN | accuracy 0.855 vs majority 0.834; macro-F1 0.38 (minority atmospheres poorly predicted); `sulfide_ood` has only 2 labelled test rows. |
| Impurity-risk classifier | LIMITED_DOMAIN | AUC 0.65 (chrono), 0.68 (chemsys), 0.62 (sulfide_ood); weak but above chance. |
| MatBERT dense retrieval | IMPLEMENTED, not deployed | after fixing a tokenizer-loading defect (transformers 5 built a 5-token vocabulary from `vocab_file=`), MatBERT passes self-retrieval (0.925) but hybrid-MatBERT is worse than hybrid-MiniLM (hit@10 0.658 vs 0.764). MiniLM is deployed. |
| End-to-end agent vs non-LLM pipeline | caveat | the full system's emitted routes are all physically admissible, but literature precursor agreement is not better than the ML pipeline (exact over all queries 0.46 vs 0.52), median \|ΔT\| is 207 °C, retrieval changes no decision, and sulfide targets are recommended in only 3 of 8 cases (`END_TO_END_BENCHMARK.md`). n = 48, single seed. |

## 4. Not done

* **ULSA synthesis-action annotations (C)** and the **MatBERT synthesis-paragraph classifier (F2)** were acquired
  and checksummed but not integrated or validated: no component consumes action sequences, and the classifier
  would only filter paragraphs, which the structured datasets A/B already provide. They are not claimed as validated.
* **causal-conv1d** CUDA kernels are not installed (no `nvcc` in WSL, and the Hugging Face kernel hub has no compatible
  build: `reports/ml/llm_kernel_check.json`), so Qwen3.5's short convolutions run the PyTorch reference path. Measured
  greedy decoding with planner prompts: ~42 tokens/s. Hub kernels for the other layers gave ≤ 6 % speed-up and changed
  greedy outputs after 45–49 tokens, so they are not used. Throughput limits the benchmark to 48 queries.
* No hyper-parameter search for the LoRA run (single configuration, r = 16).

## 5. Data limitations

* Datasets A and B are text-mined/LLM-extracted; extraction errors propagate into labels (`DATASET_PROVENANCE.md`
  lists 21,175 unparseable targets and other flags).
* Literature records report what was done, not what failed: negative examples are absent, so "admissible"
  and "agrees with literature" are the only route-level metrics; neither measures experimental success.
* Dataset A ends in 2018, so condition models use the `chrono_A` split (test ≥ 2015), whose cutoff differs from the pooled `chrono` split (test ≥ 2019).
* SFT trajectories are **synthetic** (`SYNTHETIC_TEACHER_POLICY_WITH_REAL_TOOL_OBSERVATIONS`): actions come from a
  rule-based teacher, observations from the real tools; evidence retrieval is capped at publication year 2016.
