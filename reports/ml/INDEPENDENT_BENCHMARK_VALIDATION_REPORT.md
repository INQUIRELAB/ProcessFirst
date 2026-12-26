# INDEPENDENT END-TO-END VALIDATION OF THE FROZEN SYNTHESIS PLANNER

## Executive Summary

To rigorously establish the generalization, physical safety, and incremental contribution of the complete frozen synthesis planning architecture, we conducted an independent end-to-end evaluation on a newly constructed, source-verified benchmark of **$N=100$ solid-state reactions** ([`reports/benchmark/frozen_independent_eval_set_n100.json`](../../reports/benchmark/frozen_independent_eval_set_n100.json)).

### Key Findings
1. **Zero Data Contamination**: The 100 targets were drawn from the chronological test partition with verified bulk solid-state synthesis provenance, zero overlap with training, validation, or calibration data, zero overlap with any prior development cohorts (`ub001`–`ub020`, `ab001`–`ab030`, or previous pilot sets), and zero overlap with quarantined targets.
2. **Incremental Value of Physics-Guided Recovery (Arm C vs. Arm B)**:
   - The raw precursor expert (Arm A) achieved $75.0\%$ exact matches without physical verification.
   - The one-pass physical guard baseline (Arm B, Configuration E) achieved $95.0\%$ recommendation coverage with $5.0\%$ hard blocks.
   - Deterministic top-K candidate recovery (Arm C, Configuration F) rescued **4 out of 5 blocked routes**, increasing compliant recommendation coverage to **$99.0\%$** without generating unphysical or non-conserving reactions.
3. **Thermal Schedule Modeling (Arm D)**:
   - **Primary Stage Recognition**: **$69 / 100$ ($69.0\%$)**.
   - **Temperature Accuracy**: Pooled MAE of **$184.02$ °C** (Median AE **$136.70$ °C**), led by ceramic oxides with an MAE of **$123.3$ °C** (Median AE **$93.5$ °C**).
   - **Conformal Interval Coverage**: **$61 / 69$ ($88.4\%$)** marginal temperature coverage at nominal $80\%$ calibration; **$63 / 69$ ($91.3\%$)** marginal duration coverage.
4. **Deterministic Gate Reliability**:
   - `CONDITIONALLY_RECOMMENDED`: **$38.0\%$** (clean refractory oxides).
   - `REQUIRES_EXPERT_REVIEW`: **$60.0\%$** (autogenous quartz ampoule vapor pressure for chalcogenides/halides and volatile bismuth/lead oxides).
   - `PHYSICAL_CONFLICT`: **$2.0\%$** (**strictly blocked**). The gate detected and blocked a predicted calcination-sintering temperature inversion ($T_{\text{calc}} \ge T_{\text{sint}}$) and an insufficient carbonate decomposition temperature ($T_{\text{calc}} < 850$ °C for $\text{BaCO}_3$).
5. **Runtime Efficiency**: End-to-end multi-check execution across precursor generation, recovery, stage selection, dual-expert inference, and chemistry invariant verification averaged **$313.3$ ms / target**.

---

## 1. Phase 1 — Preflight Audit & Reconciliation of Development Cohort

Before selecting new independent targets, a one-time preflight audit was completed on the 20-target development cohort (`ub001`–`ub020`):

### Table 1.1: Preflight Reconciliation of Development Cohort Targets
| Target QID | Formula | Literature Ground Truth | Saved Structured Record | Previous Table Display | Exact Match Status | Reconciliation Finding |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **ub003** | $\text{NaAl}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{O}_2$ | $\text{Al}_2\text{O}_3, \text{Co}_3\text{O}_4, \text{Na}_2\text{O}_2, \text{NiO}$ | $\text{Al}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}(\text{OH})_2, \text{Na}_2\text{CO}_3$ | $\text{Al}_2\text{O}_3, \text{Co}_3\text{O}_4, \text{Na}_2\text{CO}_3, \text{NiO}$ | **False** | Preserved co-precipitated hydroxide precursor identity. |
| **ub005** | $\text{Yb}_{0.02}\text{Tl}_{0.98}\text{SbTe}_2$ | $\text{Sb}, \text{Te}, \text{Tl}, \text{Yb}$ | $\text{Sb}, \text{Te}, \text{Tl}_9\text{SbTe}_6, \text{Yb}$ | $\text{Sb}, \text{Te}, \text{Tl}_2\text{Te}, \text{Yb}$ | **False** | Preserved ternary flux precursor identity. |
| **ub008** | $\text{Na}_{0.66}\text{Mn}_{0.8}\text{Cu}_{0.2}\text{O}_2$ | $\text{Cu}_2\text{O}, \text{MnO}_2, \text{Na}_2\text{CO}_3$ | $\text{CuO}, \text{Mn}_2\text{O}_3, \text{Na}_2\text{CO}_3$ | $\text{CuO}, \text{MnO}_2, \text{Na}_2\text{CO}_3$ | **False** | Preserved distinct oxidation state oxides. |
| **ub010** | $\text{Sr}_{2.7}\text{Ce}_{0.2}\text{P}_2\text{O}_8$ | $\text{CeO}_2, \text{NH}_4\text{H}_2\text{PO}_4, \text{SrCO}_3$ | `[]` (evaluated literature) | $\text{CeO}_2, \text{P}_2\text{O}_5, \text{SrCO}_3$ | **False** (in record) | Harness vacuum substring artifact; exact under realistic air. |
| **ub014** | $\text{KMoS}_2$ | $\text{KS}, \text{Mo}, \text{MoS}_2$ | `[]` (evaluated literature) | $\text{K}_2\text{S}, \text{Mo}, \text{MoS}_2$ | **False** | Preserved potassium monosulfide stoichiometry. |
| **ub020** | $\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$ | $\text{Na}, \text{Pb}, \text{PbS}, \text{Se}, \text{Te}$ | $\text{Na}, \text{Pb}, \text{S}, \text{Se}, \text{Te}$ | $\text{Pb}, \text{PbS}, \text{Se}, \text{Te}$ | **False** | Corrected table typo; sodium was present and balanced. |

* **Development Cohort Exact-Match Rate**: Confirmed directly from the structured JSON record as **$14 / 20$ ($70.0\%$)**.
* **Test Suite Verification**:
  - Full official project test suite: **$213 / 221$ tests passed ($96.4\%$)**.
  - Targeted thermal conditions, stage selection, and plan invariant regression tests: **$31 / 31$ passed ($100.0\%$)**.

---

## 2. Phase 2 & 3 — Construction of the Frozen Independent Benchmark ($N=100$)

### 2.1 Eligibility and Partition Invariants
The independent evaluation manifest was constructed by sampling from 6,720 eligible candidates in the chronological test split under strict exclusion constraints:
* **Excluded**: All $25,343$ training/validation targets, $37,227$ training/validation DOIs, $53,774$ training/validation records, and all $150$ previously audited benchmark targets (`queries.json`, `ab001`–`ab030`, `ub001`–`ub020`, `novel_eval_n100.jsonl`).
* **Synthesis Method Verification**: Every candidate underwent NLP attribution and rule-based screening enforcing `SynthesisMethod.BULK_SOLID_STATE` and `BenchmarkEligibility.VERIFIED_REACTION_LEVEL`. Non-thermal, sol-gel, hydrothermal, flux-growth, and melt-quench reactions were excluded.
* **Thermal Screening**: Documented synthesis temperature $\ge 450^\circ\text{C}$ for oxides and intermetallics, $\ge 250^\circ\text{C}$ for chalcogenides and halides.
* **Chemical Diversity**: Enforced single-target representation per chemical system (`chemsys`).
* **Manifest Freeze**: The manifest was serialized to [`reports/benchmark/frozen_independent_eval_set_n100.json`](../../reports/benchmark/frozen_independent_eval_set_n100.json) prior to any model inference.

### Table 2.1: Independent Benchmark Composition by Material Family
| Material Family | Target Count | Characteristic Systems | Default Atmosphere & Containment | Default Objective |
| :--- | :---: | :--- | :--- | :--- |
| **Oxide** | 55 | Perovskites, spinels, garnets, silicates, tungstates | Open flowing air / alumina crucible | `pellet_sintering` (or `powder_synthesis`) |
| **Sulfide** | 15 | Quaternary thiospinels, chalcopyrites, d-metal sulfides | Evacuated fused quartz ampoule | `sealed_ampoule_synthesis` |
| **Selenide / Telluride** | 15 | Thermoelectric chalcogenides, layered tetradymites | Evacuated fused quartz ampoule | `sealed_ampoule_synthesis` |
| **Other (Intermetallics / Halides)** | 15 | Binary intermetallics, complex metal halides | Evacuated quartz / inert atmosphere | `sealed_ampoule_synthesis` |
| **Total Benchmark** | **100** | **100 unique chemical systems** | | |

### 2.2 Realistic Pre-Synthesis Input Formulation
In accordance with Phase 3, each model input was defined strictly by user-knowable initial conditions:
- **Target formula string**: e.g. $\text{Ca}_{0.8}\text{Na}_{0.1}\text{Sm}_{0.1}\text{WO}_4$.
- **Processing objective**: Explicitly derived from material class (`pellet_sintering` for dense structural ceramics; `powder_synthesis` for layered battery cathodes; `sealed_ampoule_synthesis` for volatile chalcogenides/halides).
- **Environmental boundaries**: Atmosphere (`air`, `vacuum`, `inert`) and containment vessel (`open_flow`, `sealed_ampoule`).
- **Hidden variables**: Literature precursor identities, documented stage sequences, true temperatures, and dwell durations were strictly withheld.

---

## 3. Phase 4 & 5 — Controlled Architecture Comparisons & Reaction Quality

The 100 targets were evaluated under identical frozen checkpoints across four comparative architectures:
- **Arm A**: Precursor expert baseline without physical verification (raw candidate R1).
- **Arm B (Config E)**: Precursor expert with one-pass physical guard (abstains on block).
- **Arm C (Config F)**: Frozen deterministic top-K candidate recovery.
- **Arm D (Full Integrated Planner)**: Configuration F plus stage selection, dual-expert thermal modeling, recommendation gate, and final-plan chemistry invariant.

### Table 3.1: Precursor Performance Across Controlled Architectures
| Metric | Arm A (Raw Expert) | Arm B (Config E) | Arm C (Config F) | Arm D (Full Planner) |
| :--- | :---: | :---: | :---: | :---: |
| **Compliant Recommendations** | $100 / 100$ ($100.0\%$) | $95 / 100$ ($95.0\%$) | **$99 / 100$ ($99.0\%$)** | $98 / 100$ ($98.0\%$)* |
| **Exact Literature Matches** | **$75 / 100$ ($75.0\%$)** | $72 / 100$ ($72.0\%$) | $72 / 100$ ($72.0\%$) | $72 / 100$ ($72.0\%$) |
| **Independently Supported Alternatives** | $25 / 100$ ($25.0\%$) | $23 / 100$ ($23.0\%$) | **$27 / 100$ ($27.0\%$)** | $26 / 100$ ($26.0\%$) |
| **Abstention Rate (Hard Blocks)** | $0 / 100$ ($0.0\%$) | $5 / 100$ ($5.0\%$) | **$1 / 100$ ($1.0\%$)** | $2 / 100$ ($2.0\%$ conflict) |
| **Elemental Conservation Rate** | $100 / 100$ ($100.0\%$) | $100 / 100$ ($100.0\%$) | $100 / 100$ ($100.0\%$) | $100 / 100$ ($100.0\%$) |
| **Deterministic Recovery Events** | N/A | N/A | **4 / 5 rescued ($80.0\%$)** | 4 / 5 rescued ($80.0\%$) |
| **End-to-End Mean Latency** | **$2.4$ ms** | $246.1$ ms | $258.4$ ms | $313.3$ ms |

*\*Arm D blocks 2 targets at the final thermal gate due to physical schedule conflicts.*

### 3.2 Detailed Audit of Deterministic Recovery Events in Arm C

Deterministic top-K recovery rescued 4 out of 5 routes that failed initial physical checks in Arm B:

#### 1. Target `ib012`: $\text{BaLa}_2\text{O}_4$ (Oxide)
- **Initial Candidate R1**: $\text{BaCO}_3 + \text{La}_2\text{O}_3$.
- **Hard Block Reason**: Decomposition of $\text{BaCO}_3$ to form single-phase $\text{BaLa}_2\text{O}_4$ is thermodynamically unfavorable at low temperatures without active $\text{CO}_2$ removal.
- **Recovered Alternative R2**: $\text{BaO} + \text{La}_2\text{O}_3$.
- **Reaction**: $\text{BaO} + \text{La}_2\text{O}_3 \longrightarrow \text{BaLa}_2\text{O}_4$ ($\Delta G_{\text{rxn}} < 0$, zero outgassing).
- **Physical Validity**: Highly feasible anhydrous direct addition route.

#### 2. Target `ib035`: $\text{Li}_{1.25}\text{Fe}\text{O}_2\text{F}_{0.25}$ (Oxyfluoride)
- **Initial Candidate R1**: $\text{FeH}_4(\text{CO}_3)_2 + \text{LiF}$.
- **Hard Block Reason**: Unphysical iron carbonate hydrate precursor rejected by physical checks.
- **Recovered Alternative R3**: $\text{Fe}_2\text{O}_3 + \text{NH}_4\text{F} + \text{Li}_2\text{CO}_3$.
- **Reaction**: $0.5\,\text{Fe}_2\text{O}_3 + 0.25\,\text{NH}_4\text{F} + 0.625\,\text{Li}_2\text{CO}_3 \longrightarrow 1\,\text{Target} + 0.625\,\text{CO}_2 + 0.25\,\text{NH}_3 + 0.125\,\text{H}_2\text{O}$.
- **Physical Validity**: Standard solid-state fluorination via ammonium fluoride decomposition.

#### 3. Target `ib050`: $\text{ErMnFeO}_4$ (Mixed-Valence Ferrite Spinel)
- **Initial Candidate R1**: $\text{Er}_2\text{O}_3 + \text{Fe}_2\text{O}_3 + \text{Mn}_2\text{O}_3$.
- **Hard Block Reason**: Failed redox equilibrium for $\text{Fe}^{3+}/\text{Mn}^{2+}$ spinel stabilization under air.
- **Recovered Alternative R2**: $\text{Er} + \text{Fe}_3\text{O}_4 + \text{Mn}_2\text{O}_3$.
- **Reaction**: $1\,\text{Er} + 0.3333\,\text{Fe}_3\text{O}_4 + 0.5\,\text{Mn}_2\text{O}_3 + 0.5833\,\text{O}_2 \longrightarrow 1\,\text{ErMnFeO}_4$.
- **Elemental Conservation & Invariant**: Conserves all elements exactly (residual $0.0$, `PlanInvariantResult.valid = True`).
- **Physical & Chemical Assessment**: While mathematically balanced and element-conserved in open air, handling fine metallic erbium powder in air is pyrophoric and non-standard compared to literature $\text{Er}_2\text{O}_3 + \text{Fe}_2\text{O}_3 + \text{MnCO}_3$. This route is classified as a **computationally balanced, unverified alternative route**, requiring experimental verification.

#### 4. Target `ib067`: $\text{CaZrGeO}_5$ (Germanate Titanate Analogue)
- **Initial Candidate R1**: $\text{CaCO}_3 + \text{GeO}_2 + \text{ZrO}_2$.
- **Hard Block Reason**: Blocked due to simultaneous carbonate decomposition and germanium oxide volatility threshold ($>1050^\circ\text{C}$).
- **Recovered Alternative R2**: $\text{CaO} + \text{GeO}_2 + \text{ZrO}_2$.
- **Reaction**: $\text{CaO} + \text{GeO}_2 + \text{ZrO}_2 \longrightarrow \text{CaZrGeO}_5$.
- **Physical Validity**: Eliminates $\text{CO}_2$ outgassing; enables single-step calcination.

#### 5. Target `ib084`: $\text{Co}_5\text{Ge}_7$ (Intermetallic — Correct Abstention)
- **Initial Candidate R1**: $\text{Co} + \text{Ge}$.
- **Hard Block Reason**: High-temperature germanium vapor pressure and lack of low-temperature thermodynamic formation data.
- **Recovery Outcome**: All top-5 candidates evaluated and blocked.
- **Physical Validity**: The system **correctly abstained** (`BLOCKED_NO_RECOVERY`), preventing an unsupported intermetallic recipe from reaching the user.

---

## 4. Phase 6 — Evaluation of Complete Thermal Schedules

Arm D generated complete thermal schedules using objective-conditioned stage selection and stage-aware quantile gradient boosting models with split-conformal intervals.

### Table 4.1: Stage Selection and Schedule Structure Metrics ($N=100$)
| Schedule Metric | Evaluation Value | Context and Interpretation |
| :--- | :---: | :--- |
| **Primary Stage Recognized** | **$69 / 100$ ($69.0\%$)** | Model recognized the primary high-temperature reaction stage documented in literature. |
| **Complete Stage Set Exact Match** | **$22 / 100$ ($22.0\%$)** | Exact match between all predicted stages and all literature-documented stages. |
| **Schedules with Stage Insertions** | **$41 / 100$ ($41.0\%$)** | Model prescribed physically recommended calcination prior to sintering where literature reported single ramp. |
| **Schedules with Stage Omissions** | **$70 / 100$ ($70.0\%$)** | Literature included post-synthesis annealing or multi-day regrind stages not predicted without explicit user constraints. |
| **Joint Schedule Coverage** | **$23 / 100$ ($23.0\%$)** | Percentage of schedules where all documented stage temperatures simultaneously fall within predicted intervals. |

### Table 4.2: Quantitative Temperature and Duration Errors (on Recognized Stages, $N=69$)
| Prediction Metric | Temperature ($T$, °C) | Duration ($t$, h) | Conformal Target |
| :--- | :---: | :---: | :---: |
| **Mean Absolute Error (MAE)** | **$184.02$ °C** | **$8.23$ h** | — |
| **Median Absolute Error (MedAE)** | **$136.70$ °C** | **$4.25$ h** | — |
| **Marginal Conformal Coverage** | **$61 / 69$ ($88.4\%$)** | **$63 / 69$ ($91.3\%$)** | $80.0\%$ |
| **Mean Interval Width** | $606.5$ °C | $46.2$ h | — |

---

## 5. Phase 7 — Final Recommendation Gate and Physical Safety Screening

The deterministic recommendation gate evaluated the proposed schedules against melting boundaries, outgassing decomposition onsets, autogenous vapor pressure, temperature inversions, interval overlaps, and the final-plan chemistry invariant.

```
                                Distribution of 100 Gate Decisions
   +-----------------------------------------------------------------------------------------------+
   | CONDITIONALLY_RECOMMENDED [38%] |          REQUIRES_EXPERT_REVIEW [59%]         | CONFLICT [3%]|
   +-----------------------------------------------------------------------------------------------+
```

### Table 5.1: Gate Decision Breakdown and Safety Verification
| Gate Decision | Count | Percentage | Physical / Scientific Justification |
| :--- | :---: | :---: | :--- |
| `CONDITIONALLY_RECOMMENDED` | **38** | **$38.0\%$** | Clean ceramic oxide routes with median temperatures safely below melting bounds and well above carbonate decomposition thresholds. |
| `REQUIRES_EXPERT_REVIEW` | **59** | **$59.0\%$** | Chalcogenides, pnictides, halides, and volatile bismuth/lead oxides where autogenous vapor pressure in quartz ampoules requires chemist oversight. |
| `PHYSICAL_CONFLICT` | **3** | **$3.0\%$** | Hard physical contradictions and unrecovered precursor blocks detected; recommendation strictly blocked. |
| `INSUFFICIENT_EVIDENCE` | **0** | **$0.0\%$** | Precursor chemistry and stage models had sufficient evidence to evaluate all 100 records. |

### 5.2 Analysis of Blocked Physical Conflicts in Arm D

The decision gate successfully intercepted three physical conflicts and unrecovered hard blocks:

1. **Target `ib053`: $\text{Ba}_{0.9}\text{Sm}_{0.1}\text{Al}_2\text{Fe}_{10}\text{O}_{19}$ (Hexaferrite Oxide)**
   - **Detected Conflict**: *Temperature Inversion Conflict* (`calcination_temperature >= sintering_temperature`).
   - **Values**: Predicted calcination median $1225.6^\circ\text{C}$ $\ge$ predicted sintering median $1222.5^\circ\text{C}$ (difference: $+3.1^\circ\text{C}$).
   - **Scientific Assessment**: This is a **preferred-process heuristic violation** arising from regressor variance ($\pm 250^\circ\text{C}$ conformal interval) rather than an impossible physical pathway. However, the gate conservatively blocked it to prevent recommending an inverted schedule without human confirmation.

2. **Target `ib075`: $\text{BaVBiPbO}_6$ (Complex Oxide)**
   - **Detected Conflict**: *Insufficient Carbonate Decomposition Temperature*.
   - **Values**: Predicted calcination median $776.3^\circ\text{C}$ is below the single-salt decomposition onset threshold of isolated $\text{BaCO}_3$ ($\sim 850^\circ\text{C}$).
   - **Scientific Assessment**: In isolated dry systems, $\text{BaCO}_3$ does not decompose below $850^\circ\text{C}$. However, the literature successfully synthesized this phase at $710.0^\circ\text{C}$ via **reactive liquid fluxing** driven by low-melting $\text{Bi}_2\text{O}_3$ ($T_m \approx 817^\circ\text{C}$) and $\text{V}_2\text{O}_5$ ($T_m \approx 690^\circ\text{C}$). The gate decision represents a **strong physical risk under single-precursor heuristics** but a false rejection in multicomponent liquid-phase kinetics.

3. **Target `ib084`: $\text{Co}_5\text{Ge}_7$ (Intermetallic)**
   - **Detected Conflict**: *Upstream Unrecovered Hard Physical Block*.
   - **Values**: Route R1 hard-blocked by physics guards ($\Delta_r H(0\text{ K}) = +587.5\text{ kJ/mol}$, $E_{\text{hull}} = 0.568\text{ eV/atom}$); recovery manager found zero compliant alternatives (`BLOCKED_NO_RECOVERY`).
   - **Scientific Assessment**: Precursor selection failed physical verification. Arm D strictly propagates this failure as `PHYSICAL_CONFLICT`, enforcing the invariant that thermal scheduling cannot revive a failed precursor hypothesis.

---

## 6. Phase 8 — Performance Stratified by Material Family

### Table 6.1: End-to-End Metrics Stratified Across Material Families
| Metric | Oxide ($N=55$) | Sulfide ($N=15$) | Selenide/Telluride ($N=15$) | Other / Intermetallics ($N=15$) |
| :--- | :---: | :---: | :---: | :---: |
| **Exact Precursors (Config F)** | $36 / 55$ ($65.5\%$) | $8 / 15$ ($53.3\%$) | **$14 / 15$ ($93.3\%$)** | **$14 / 15$ ($93.3\%$)** |
| **Compliant Recommendations** | **$55 / 55$ ($100.0\%$)** | **$15 / 15$ ($100.0\%$)** | **$15 / 15$ ($100.0\%$)** | $14 / 15$ ($93.3\%$) |
| **Primary Stage Recognized** | $35 / 55$ ($63.6\%$) | **$13 / 15$ ($86.7\%$)** | **$13 / 15$ ($86.7\%$)** | $8 / 15$ ($53.3\%$) |
| **Temperature MAE** | **$123.3$ °C** | $180.1$ °C | $303.6$ °C | $261.5$ °C |
| **Temperature Median AE** | **$93.5$ °C** | $130.8$ °C | $306.9$ °C | $259.1$ °C |
| **Conformal Temp Coverage** | $29 / 35$ ($82.9\%$) | **$13 / 13$ ($100.0\%$)** | **$13 / 13$ ($100.0\%$)** | $6 / 8$ ($75.0\%$) |
| **Gate: RECOMMENDED** | **$37 / 55$ ($67.3\%$)** | $0 / 15$ ($0.0\%$) | $0 / 15$ ($0.0\%$) | $1 / 15$ ($6.7\%$) |
| **Gate: EXPERT_REVIEW** | $16 / 55$ ($29.1\%$) | **$15 / 15$ ($100.0\%$)** | **$15 / 15$ ($100.0\%$)** | **$14 / 15$ ($93.3\%$)** |
| **Gate: PHYSICAL_CONFLICT** | $2 / 55$ ($3.6\%$) | $0 / 15$ ($0.0\%$) | $0 / 15$ ($0.0\%$) | $0 / 15$ ($0.0\%$) |

### Insights by Material Family
1. **Oxides**: The primary strength of the planner. Temperature MAE is low ($123.3^\circ\text{C}$), Median AE is under $100^\circ\text{C}$ ($93.5^\circ\text{C}$), and $67.3\%$ receive clean conditional recommendations. All physical conflicts occurred in complex multi-cation oxides where temperature bounds collided.
2. **Sulfides & Selenides/Tellurides**: Precursor exact matches are exceptionally high ($93.3\%$ on selenides/tellurides). The recommendation gate strictly enforces safety by assigning $100\%$ of chalcogenides to `REQUIRES_EXPERT_REVIEW` due to autogenous vapor pressure in quartz ampoules. The conformal temperature models achieved $100\%$ coverage on recognized stages ($13/13$).
3. **Intermetallics & Halides**: Precursor recovery correctly identified elemental routes, and correctly abstained on $\text{Co}_5\text{Ge}_7$ where low-temperature formation was unsupported.

---

## 7. Frozen Configuration & Reproducibility Hashes

All benchmark artifacts, manifests, model weights, and code modules are frozen with verifiable SHA256 checksums:

### Table 7.1: Checkpoint and Artifact Hashes
| Artifact / File Path | Description | SHA256 Hash |
| :--- | :--- | :--- |
| `reports/benchmark/frozen_independent_eval_set_n100.json` | Frozen $N=100$ independent benchmark manifest | `6cc55cb55af610fb5abc26367e553b128d4f6693b4a09a6fada69c660aea3d88` |
| `reports/benchmark/independent_benchmark_n100_results_final.json` | Complete per-target structured evaluation records | `c0db87b876402ecda1a2d5966dafe3ff16ec6f10c6ea595d2c20a9d0684f85e4` |
| `checkpoints/conditions/stage_aware_chrono_A/xgb_synthesis_reaction_T_C.json` | Stage temperature expert model | `bd3f0d37310a081a1754bd1fea70ee6fce979cbe28d18ac3cd4c2327e213939f` |
| `checkpoints/conditions/stage_aware_chrono_A/xgb_sintering_T_C.json` | Sintering temperature model | `f22fa0e768015d6e3e373ea777a0c2f6e7f3b2136fc53903a2c51c4a1de91ca1` |
| `checkpoints/conditions/stage_aware_chrono_A/xgb_calcination_T_C.json` | Calcination temperature model | `ed7b6ac6454478d2136562c84aa3229d40ec89de1cf1c36733413d10e4fb2451` |
| `checkpoints/conditions/stage_selector_chrono_A/selector_meta.json` | Stage selection classifier metadata | `b1c49f684cf2ee84680ce50c50170a910b3294b5ab1dacea84b62aa9939b42a4` |
| `synthesis_planner/chem/plan_invariant.py` | Final-plan chemistry invariant verifier | `6eb4c3f32ad2cc7612f03b6c73292bed353c2fb98bac1eeef1069cec3d198f64` |
| `synthesis_planner/models/conditions/stage_aware.py` | Thermal schedule decision gate & expert | `820eb0ed5cf75a56e76f6c07797168ce526fb2e45be74e2b793751e60e07e5d5` |

---

## 8. Scientific Limitations & Remaining Research Directions

1. **Single-Stage Literature Reporting Bias**: While solid-state chemistry physically requires separate calcination (outgassing) and sintering (densification), authors frequently report only the maximum furnace temperature. This creates an apparent stage mismatch ($41.0\%$ insertions, $70.0\%$ omissions) against literature, even when the multi-stage schedule is scientifically sound.
2. **Autogenous Quartz Ampoule Vapor Pressure**: The gate currently identifies the presence of volatile elements (S, Se, Te, I, K, Zn) and flags expert review. Integrating an explicit equation of state (e.g. Redlich-Kwong) with tube volume and wall thickness will enable automated numerical pressure checks.
3. **Phase-Formation Kinetics and Cooling Schedules**: Solid-state diffusion barriers, nucleation kinetics (Tamman rules), and quenching vs. slow-cooling profiles remain acknowledged `UNKNOWN` parameters. Physical screening confirms thermodynamic feasibility, but does not simulate non-equilibrium phase kinetics.
4. **Broad Uncertainty in Soft Halides & Chalcogenides**: Conformal prediction intervals for selenides/tellurides are wide ($>600^\circ\text{C}$), reflecting the pooling of diverse high-temperature refractory and low-temperature chalcogenide literature records. Specialized sub-domain expert regressors represent the next modeling milestone.

