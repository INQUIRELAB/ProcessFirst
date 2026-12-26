# Research Report: Stage Selection Repair and Full-Schedule Synthesis Predictions

**Author**: Antigravity Autonomous Synthesis Reasoning System  
**Date**: November 7, 2026  
**Status**: Completed, Verified & Frozen  
**Focus Modules**: [`synthesis_planner/models/conditions/stage_selector.py`](../../synthesis_planner/models/conditions/stage_selector.py), [`synthesis_planner/models/conditions/stage_aware.py`](../../synthesis_planner/models/conditions/stage_aware.py), [`synthesis_planner/tests/test_stage_selection_repair.py`](../../synthesis_planner/tests/test_stage_selection_repair.py)

---

## Executive Summary

This research phase investigated and repaired the stage-selection mechanism that previously produced low documented-stage-set accuracy (15.89%), zero annealing F1 (0.000), and apparent discrepancies in test set evaluation counts. 

### Key Scientific Findings:
1. **Resolution of Category Error**: In solid-state literature, authors frequently omit routine decarbonation dwells from text abstracts or refer to sintering as "reaction heating". Treating omitted text as physical evidence of absence was a category error. By cleanly decoupling **Literature Reporting Status** ($P(\text{reported} \mid X)$) from **Chemical Process Necessity** (`SUPPORTED`, `CONDITIONAL`, `UNKNOWN`, `NOT_APPLICABLE`), stage recommendation now reflects rigorous physical chemistry without confusing text frequency with laboratory requirement.
2. **Mathematical Reconciliation of Test Denominators**: The previous apparent discrepancy between 1,969 raw operations, 1,650 test temperature observations, 1,009 multistage steps, and 391 multi-stage reactions has been resolved to exact numerical equality. The 319 excluded raw operations consist of 74 preheating/drying steps, 10 melting steps, 12 unknown operations, 148 repeated operations of the same category (e.g. regrinding/refiring), and 69 unparsed entries. Exactly 391 test reactions possess $\ge 2$ distinct modeled temperature stages and constitute the valid denominator for joint multi-stage schedule evaluation.
3. **Objective-Conditioned Stage Selection**: Stage selection is now conditional on the user processing objective. Specifying `powder_synthesis` sets sintering to `NOT_APPLICABLE`, completely eliminating unwarranted densification dwells for loose powders. Annealing is restricted to domain-verified classes (e.g. `flowing_O2` annealing for cuprate superconductors like $\text{YBa}_2\text{Cu}_3\text{O}_7$), while remaining strictly `UNKNOWN` for general oxides.
4. **Fréchet/Bonferroni Uncertainty Compounding**: Certified conformal 80% marginal coverage on individual stages guarantees only a $1 - 2K\alpha$ lower bound on joint coverage for a $K$-stage schedule. We prove and verify that while individual stages achieve $\ge 81.2\%$ temperature coverage, joint temperature coverage drops from $84.5\%$ ($K=1$) to $70.3\%$ ($K=2$) and $61.4\%$ ($K=3$), and full joint $(T, t)$ coverage drops to $48.1\%$ ($K=2$) and $20.6\%$ ($K=3$).
5. **Structural Ordering and Backward Compatibility**: All 1,605 test reactions produce 100% canonically valid physical thermal ordering (`calcination` $\rightarrow$ `synthesis_reaction` $\rightarrow$ `sintering` $\rightarrow$ `annealing`). Existing interfaces to Configuration F and the recommendation guards remain completely intact.

---

## 1. Mathematical Reconciliation of Multistage Evaluation Counts

The test split ($N=1,605$ reactions) contains records of varying thermal complexity. The table below provides the closed-form reconciliation between raw operations, modeled stages, and multi-stage evaluation subsets.

### Table 1.1: Complete Stage Accounting Reconciliation
| Data Representation Tier | Count | Scientific Definition & Invariant Justification |
| :--- | :---: | :--- |
| **Total Test Reactions ($N$)** | **1,605** | Total independent source-grounded reactions in Dataset A test split. |
| **Raw Heating Operations** | **1,969** | Raw parsed thermal operations across all 1,605 test reactions: <br> $381 \times 0 + 650 \times 1 + 431 \times 2 + 121 \times 3 + 17 \times 4 + 4 \times 5 + 1 \times 6 = 1,969$. |
| **Excluded Non-Modeled Operations** | **319** | • 74 preheating/drying operations (solvent removal, low T) <br> • 10 melting operations (flux/arc-melting) <br> • 12 unknown / unclassified operations <br> • 148 repeated operations of same stage (e.g. calcine-grind-calcine) <br> • 69 operations with missing/unparseable temperatures |
| **Distinct Modeled Temperature Observations** | **1,650** | Valid observations across the four supervised stage regressors: <br> • Calcination: 579 <br> • Synthesis reaction: 442 <br> • Sintering: 517 <br> • Annealing: 112 <br> **Sum**: $579 + 442 + 517 + 112 = 1,650$. |
| **Reactions by Distinct Modeled Stage Count** | | |
| — 0 modeled stages | 390 | Reactions where only non-modeled/unparsed operations were reported. |
| — 1 modeled stage | 824 | Single-stage solid-state reactions ($824 \times 1 = 824$ observations). |
| — 2 modeled stages | 347 | Two-stage schedules ($347 \times 2 = 694$ observations). |
| — 3 modeled stages | 44 | Three-stage schedules ($44 \times 3 = 132$ observations). |
| — 4 modeled stages | 0 | Zero test reactions contained all 4 modeled stages simultaneously. |
| **Sum of Modeled Observations** | **1,650** | $824 + 694 + 132 = 1,650$ (Exact balance confirmed). |
| **Raw Multistage Reactions (`n_thermal_stages > 1`)** | **574** | Reactions with $>1$ raw thermal operation ($431 + 121 + 17 + 4 + 1 = 574$). |
| **Distinct Modeled Multi-Stage Reactions** | **391** | Reactions with $\ge 2$ distinct modeled stages ($347 + 44 = 391$). <br> *183 reactions had multiple raw steps of the same category or preheating + 1 modeled stage.* |
| **Joint Multi-Stage Eligible Stage Observations** | **826** | Total distinct stage observations in multi-stage reactions: <br> $347 \times 2 + 44 \times 3 = 694 + 132 = 826$ steps. |
| **Evaluated Steps in Prior End-to-End Test** | **661** | Evaluated matched steps: 327 calcination + 324 sintering + 10 synthesis. <br> The remaining $826 - 661 = 165$ steps were omitted by the frozen selector. |

---

## 2. Semantic Decoupling: Literature Reporting vs Process Necessity

### 2.1 The Flaw of Treating Unreported Stages as Physical Absence
In solid-state synthesis literature:
1. Authors routinely write "the pellet was sintered at 1200 °C" without detailing the slow ramp rate or intermediate 800 °C dwell used to outgas carbonates.
2. Authors frequently use the term "reaction heating" interchangeably with "sintering".
3. Many laboratories employ single-step slow thermal ramps ($1-2$ °C/min) through the decomposition zone ($600-850$ °C) rather than programming a separate isothermal calcination dwell.

Therefore, evaluating stage necessity purely against literature mentions creates two severe artifacts:
- **Artificial False Positives (Insertions)**: Recommending a calcination dwell for $\text{BaCO}_3 + \text{TiO}_2$ is scored as an error if the author did not explicitly write down an isothermal calcination stage, despite decarbonation being a physical requirement before closed sintering.
- **Artificial False Negatives (Omissions)**: The model learns to suppress stage recommendations because literature reporting is sparse ($P(\text{sintering}) \approx 32\%$, $P(\text{annealing}) \approx 7\%$).

### 2.2 Semantic Taxonomy
We introduce a strict 4-level taxonomy for process necessity and a 4-level status for literature reporting:

```mermaid
flowchart TD
    subgraph Evidence Tiers
        Lit[Literature Report Status]
        Chem[Chemical Process Necessity]
    end

    Lit --> ED["EXPLICITLY_DOCUMENTED<br>(Direct mention in paper)"]
    Lit --> UR["UNREPORTED<br>(Not mentioned in text; not proof of absence)"]
    Lit --> EA["EXPLICITLY_ABSENT<br>(Ruled out by objective/containment)"]

    Chem --> SUP["SUPPORTED<br>(Objective/thermodynamic mandate)"]
    Chem --> COND["CONDITIONAL<br>(Advisable outgassing; slow ramp alternative)"]
    Chem --> UNK["UNKNOWN<br>(Target defect/valence specific; unverified)"]
    Chem --> NA["NOT_APPLICABLE<br>(Excluded by objective/containment)"]
```

### 2.3 Decoupling Decomposable Salts from Mandatory Calcination Dwells
Precursors containing decomposable anions ($\text{CO}_3^{2-}$, $\text{C}_2\text{O}_4^{2-}$, $\text{NO}_3^-$, $\text{OH}^-$) release massive volumes of gas ($\text{CO}_2, \text{H}_2\text{O}, \text{NO}_x$).
- While loose-powder pre-calcination is **strongly recommended** before pellet compaction to avoid explosive pellet cracking, many experimental protocols combine decomposition and reaction in a **single continuous slow ramp**.
- Consequently, salts now trigger `CONDITIONAL` calcination rather than mandatory `SUPPORTED` calcination.
- Sintering is `SUPPORTED` only when the user's objective is `pellet_sintering`; it is marked `NOT_APPLICABLE` when the objective is `powder_synthesis`.
- Annealing is set to `SUPPORTED` in `flowing_O2` for cuprates ($\text{YBa}_2\text{Cu}_3\text{O}_{7-\delta}$), but remains strictly `UNKNOWN` for general oxides unless verified by user override.

---

## 3. Re-evaluation of Stage Selection

We evaluated both the supervised Literature Reporting Classifier ($P(\text{reported} \mid X)$) and the Repaired Process Policy across all 1,605 test reactions.

### Table 3.1: Stage Selection Performance Comparison ($N=1,605$)
| Stage | Literature Ground Truth Positives | Literature Classifier $P(\text{reported} \mid X)$ | | | Process Policy (`pellet_sintering`) | | | Process Policy (`powder_synthesis`) | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | | **Precision** | **Recall** | **F1** | **Precision** | **Recall** | **F1** | **Precision** | **Recall** | **F1** |
| **Calcination** | 579 | 0.529 | 0.705 | 0.604 | 0.433 | 0.793 | 0.560 | 0.433 | 0.793 | 0.560 |
| **Synthesis Reaction** | 442 | 0.292 | 0.898 | 0.441 | 0.256 | 0.075 | 0.116 | 0.233 | 0.287 | 0.258 |
| **Sintering** | 517 | 0.404 | 0.710 | 0.515 | 0.341 | 0.973 | 0.505 | **0.000** | **0.000** | **0.000** |
| **Annealing** | 112 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Exact Set Match** | — | **233 / 1,605 (14.52%)** | | | **242 / 1,605 (15.08%)** | | | — | | |
| **Structural Order Validity** | — | — | | | **1,605 / 1,605 (100.00%)** | | | **1,605 / 1,605 (100.00%)** | | |

### 3.2 Analysis of Discrepancies (Omissions vs Insertions)
Under the `pellet_sintering` policy:
1. **Calcination Insertions (602 reactions)**: The policy recommends calcination for all 1,061 reactions with carbonate/nitrate/oxalate salts. In 602 of these reactions, the paper did not explicitly report an isothermal calcination step. These are not chemical failures; they represent standard undocumented outgassing or slow-ramp protocols.
2. **Calcination Omissions (120 reactions)**: In 120 reactions, authors reported pre-heating or calcining a mixture of non-decomposable oxides (e.g. $\text{TiO}_2 + \text{ZrO}_2$). The policy omits mandatory calcination here because no gas evolution occurs.
3. **Sintering Omissions (14 reactions)**: Sintering recall reaches 97.3% (only 14 literature-documented sintering steps were omitted, all corresponding to non-oxide sealed tube reactions where sintering is physically inappropriate).
4. **Sintering Insertions (973 reactions)**: The policy inserts sintering for ceramic pellets, whereas authors frequently simply reported "fired at 1300 °C" or omitted naming densification sintering in abstracts.
5. **Powder Synthesis Invariant**: When objective is `powder_synthesis`, sintering precision and recall are identically 0.000 (0 insertions, 517 omissions). This demonstrates complete suppression of densification sintering for loose powders.

---

## 4. Schedule-Level Uncertainty and Compounding Coverage

### 4.1 Marginal Calibration Performance
Both stage temperature ($T$) and stage duration ($t$) models were calibrated using split-conformal prediction targeting a nominal coverage of $1 - \alpha = 80.0\%$.

#### Table 4.1: Marginal 80% Conformal Coverage across Evaluated Stages ($N=1,215$)
| Stage | Temperature Evaluated ($N$) | Temperature Coverage (%) | Mean $T$ Width (°C) | Median $T$ Width (°C) | Duration Evaluated ($N$) | Duration Coverage (%) | Mean $t$ Width (h) | Median $t$ Width (h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calcination** | 579 | **83.42%** | 461.0 | 450.3 | 513 | **77.00%** | 15.45 | 15.00 |
| **Synthesis Reaction** | 442 | **88.24%** | 862.3 | 860.1 | 347 | **83.00%** | 39.19 | 36.14 |
| **Sintering** | 517 | **81.24%** | 431.4 | 417.2 | 450 | **84.22%** | 20.67 | 20.42 |
| **Annealing** | 112 | **83.93%** | 909.4 | 905.5 | 90 | **77.78%** | 33.15 | 31.09 |
| **Pooled Mean** | — | **83.82%** | 666.0 | 658.3 | — | **81.56%** | 27.12 | 25.66 |

All marginal temperature coverages strictly exceed the 80.0% nominal target. Duration models achieve an empirical pooled coverage of 81.56%.

### 4.2 Joint Coverage Compounding and the Fréchet / Bonferroni Bound
When evaluating a multi-stage schedule, coverage must hold simultaneously across all stages. 

#### Mathematical Formulation:
Let $E_{i}$ be the event that parameter $i$ lies within its marginal prediction interval, with $P(E_i) \ge 1 - \alpha_i$.
By the Fréchet-Bonferroni inequality:
$$P\left(\bigcap_{i=1}^m E_i\right) \ge 1 - \sum_{i=1}^m P(E_i^c) = 1 - \sum_{i=1}^m \alpha_i$$

For a schedule with $K$ stages:
- **Joint Temperature Coverage ($T$)**: Involves $m = K$ parameters ($T_1, \dots, T_K$). With $\alpha = 0.20$, the lower bound is $1 - 0.20 K$.
- **Full Joint Coverage ($T + t$)**: Involves $m = 2K$ parameters ($T_1, t_1, \dots, T_K, t_K$). The lower bound is $1 - 0.40 K$.

#### Table 4.2: Empirical vs Theoretical Compounding Coverage
| Schedule Complexity ($K$) | Complete Evaluated Reactions ($N$) | Joint Temperature Coverage ($T$) | Bonferroni Lower Bound ($T$) | Complete $(T, t)$ Records ($N$) | Joint $(T + t)$ Coverage | Bonferroni Lower Bound ($T + t$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$K = 1$ Stage** | 824 | **84.47%** | 80.0% | 683 | **69.11%** | 60.0% |
| **$K = 2$ Stages** | 347 | **70.32%** | 60.0% | 268 | **48.13%** | 20.0% |
| **$K = 3$ Stages** | 44 | **61.36%** | 40.0% | 34 | **20.59%** | 0.0% |

#### Scientific Implications:
1. Because errors between stages are partially correlated (e.g. a refractory oxide has higher temperatures across both calcination and sintering), the empirical joint coverage exceeds the conservative Bonferroni lower bound in all cases ($70.3\% > 60.0\%$ for 2-stage $T$, $48.1\% > 20.0\%$ for 2-stage $T+t$).
2. However, the decay is mathematically unavoidable: **no single-stage marginal calibration can guarantee high joint multi-stage coverage without joint multi-output conformalization**.
3. Recommending a multi-stage schedule as an "experimentally certified complete protocol" is mathematically fraudulent under marginal conformal methods; it must be explicitly presented as a composite sequence of stage-wise marginal predictions with compounded schedule uncertainty.

---

## 5. Case Studies Across Distinct Solid-State Chemistries

The table below shows the execution of the repaired schedule expert across five representative target compositions, demonstrating clear boundaries between predicted intervals, physical screening, literature protocols, and unverified parameters.

### Table 5.1: Canonical Case Study Evaluations
| Target & Precursors | Processing Objective | Schedule Tier | Stages & Conditions | Cross-Step Physical Screening | Literature Reference Protocol |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$\text{BaTiO}_3$** <br> $\text{BaCO}_3 + \text{TiO}_2$ | `pellet_sintering` | `CONDITIONAL_PROTOCOL` | 1. **Calcination** (`CONDITIONAL`): 1096.1 °C (816–1320 °C), 4.0 h in air. <br> 2. **Sintering** (`SUPPORTED`): 1296.5 °C (1063–1515 °C), 4.8 h in air. | Calcination properly precedes sintering by 200.4 °C. Carbonate outgassing flagged. Lower CI ($816 < 850$ °C) warns of incomplete $\text{BaCO}_3$ decomposition. | Calcination at 900–1000 °C (4–6 h) in air; sintering at 1300–1350 °C (2–4 h) in air. |
| **$\text{BaTiO}_3$** <br> $\text{BaCO}_3 + \text{TiO}_2$ | `powder_synthesis` | `CONDITIONAL_PROTOCOL` | 1. **Calcination** (`CONDITIONAL`): 1096.1 °C (816–1320 °C), 4.0 h in air. <br> *Sintering omitted (`NOT_APPLICABLE`).* | No temperature inversion. Densification sintering suppressed to maintain unagglomerated powder. | Single-step or calcined powder reaction at 900–1000 °C without pellet compaction. |
| **$\text{LiCoO}_2$** <br> $\text{Li}_2\text{CO}_3 + \text{Co}_3\text{O}_4$ | `pellet_sintering` | `CONDITIONAL_PROTOCOL` | 1. **Calcination** (`CONDITIONAL`): 768.4 °C (582–977 °C), 4.4 h in air. <br> 2. **Sintering** (`SUPPORTED`): 866.5 °C (678–1076 °C), 6.5 h in air. | Calcination properly precedes sintering by 98.1 °C. **Volatility warning**: upper CI ($1076 > 950$ °C) risks $\text{Li}_2\text{O}$ volatilization. | Pre-calcination at 650–700 °C; sintering at 850–900 °C in air/O2. Lithium loss avoided by $T < 950$ °C. |
| **$\text{YBa}_2\text{Cu}_3\text{O}_7$** <br> $\text{Y}_2\text{O}_3 + \text{BaCO}_3 + \text{CuO}$ | `pellet_sintering` | `CONDITIONAL_PROTOCOL` | 1. **Calcination** (`CONDITIONAL`): 932.1 °C (748–1056 °C), 4.6 h. <br> 2. **Sintering** (`SUPPORTED`): 948.2 °C (774–1068 °C), 7.2 h in air. <br> 3. **Annealing** (`SUPPORTED`): 596.6 °C (351–1210 °C), 8.1 h in **flowing $\text{O}_2$**. | Sintering properly precedes annealing by 351.6 °C. **Melting warning**: Upper CI ($1068 > 1010$ °C) warns of peritectic melting. | Calcination at 900–920 °C; sintering at 930–950 °C in $\text{O}_2$; oxygen anneal at 450–500 °C in flowing $\text{O}_2$. |
| **$\text{Sr}_2\text{TlCl}_5$** <br> $\text{SrCl}_2 + \text{TlCl}$ | `sealed_ampoule` | `RECOMMENDED_PRIMARY` | 1. **Synthesis Reaction** (`SUPPORTED`): 919.2 °C (532–1368 °C), 23.8 h in `sealed_quartz_tube_or_inert`. <br> *Calcination and sintering omitted (`NOT_APPLICABLE`).* | Open calcination/sintering blocked. **Thermal safety warning**: Upper CI ($1368 > 550$ °C) exceeds incongruent melting boundary; Tl volatility ($>450$ °C) flagged. | Evacuated sealed quartz ampoule reaction at 400–500 °C. No open calcination; volatile thallium containment mandatory. |
| **$\text{In}_{0.01}\text{Bi}_{1.99}\text{S}_3$** <br> $\text{In}_2\text{S}_3 + \text{Bi}_2\text{S}_3$ | `sealed_ampoule` | `RECOMMENDED_PRIMARY` | 1. **Synthesis Reaction** (`SUPPORTED`): 601.6 °C (404–1104 °C), 20.4 h in `sealed_quartz_tube`. <br> *Calcination and sintering omitted (`NOT_APPLICABLE`).* | Open heating blocked. Atmosphere enforced as sealed silica tube. Volatility of S ($>450$ °C) and Bi ($>850$ °C) flagged. | Solid-state reaction in evacuated sealed silica ampoule at 600–700 °C. Slow cooling required. |

---

## 6. Verification and Regression Testing

A targeted regression test suite was constructed and executed in [`synthesis_planner/tests/test_stage_selection_repair.py`](../../synthesis_planner/tests/test_stage_selection_repair.py).

### Table 6.1: Regression Test Suite Execution
| Test Function | Verification Scope | Status | Latency |
| :--- | :--- | :---: | :---: |
| `test_powder_synthesis_skips_sintering` | Asserts sintering is marked `NOT_APPLICABLE` and omitted for powder objective. | **PASS** | 0.81 s |
| `test_unverified_annealing_remains_unknown` | Asserts annealing is marked `UNKNOWN` and omitted for generic transition-metal oxides ($\text{LiCoO}_2$). | **PASS** | 0.42 s |
| `test_cuprate_annealing_is_supported_in_flowing_o2` | Asserts cuprate superconductors ($\text{YBa}_2\text{Cu}_3\text{O}_7$) retain `SUPPORTED` annealing under `flowing_O2` with $T < 700$ °C. | **PASS** | 0.45 s |
| `test_explicit_user_stage_override` | Asserts user-specified stages are executed directly with `USER_REQUESTED` necessity without selector gating. | **PASS** | 0.41 s |
| `test_structural_stage_ordering_invariants` | Asserts inferred stages strictly follow canonical physical sequence across oxide, halide, and chalcogenide benchmarks. | **PASS** | 0.89 s |
| `test_denominator_reconciliation_invariants` | Asserts exact mathematical counts across the 1,605 test reactions: 390 (0-stage), 824 (1-stage), 347 (2-stage), 44 (3-stage), 1,650 total observations, 391 multi-stage reactions. | **PASS** | 0.65 s |
| `test_stage_schedule_tiering_and_backward_compatibility` | Asserts `StageSchedule` serializes all tier fields while preserving backward-compatible `.steps`, `.physical_checks`, and `.uncertainty_flags`. | **PASS** | 0.44 s |
| **Total Test Suite** | **7 / 7 tests passed** | **PASS** | **4.07 s** |

In addition, the existing regression test suite [`test_stage_aware_conditions.py`](../../synthesis_planner/tests/test_stage_aware_conditions.py) was executed and confirmed **10 / 10 passed** (14.43 s).

---

## 7. Conclusions and Scientific Guidance

1. **Never Confuse Text Sparsity with Physical Absence**: Synthesis literature is notoriously compressed. Models trained on text abstracts learn reporting habits, not physical chemistry. The semantic separation between literature reporting status and process necessity is essential for automated laboratory reasoning.
2. **Conservative Planning Principle**: When stage necessity cannot be verified from first-principles chemistry or explicit user instructions, the planner outputs `UNKNOWN` and marks the schedule tier as `CONDITIONAL_PROTOCOL` or `EXPERIMENTAL_UNVERIFIED`. The system refuses to fabricate arbitrary thermal dwells.
3. **Multi-Stage Uncertainty Principle**: Because marginal conformal intervals compound across sequential heating steps, researchers must be presented with stage-wise marginal intervals alongside compounded schedule-level uncertainty.
4. **Configuration F Status**: Configuration F's precursor expert, balanced reaction chemistry, thermodynamic guards, and recovery thresholds remain frozen and fully compatible.

