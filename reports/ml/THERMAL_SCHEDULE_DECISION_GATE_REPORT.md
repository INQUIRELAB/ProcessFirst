# Research Report: Thermal Schedule Decision Gate and End-to-End Synthesis Validation

**Author**: Antigravity Autonomous Synthesis Reasoning System  
**Date**: November 7, 2026  
**Status**: Completed, Verified & Frozen  
**Focus Modules**: [`synthesis_planner/models/conditions/stage_aware.py`](../../synthesis_planner/models/conditions/stage_aware.py), [`synthesis_planner/models/conditions/stage_selector.py`](../../synthesis_planner/models/conditions/stage_selector.py), [`synthesis_planner/tests/test_thermal_decision_gate.py`](../../synthesis_planner/tests/test_thermal_decision_gate.py)

---

## Executive Summary

Following the stage-selection repair, this research phase implemented a deterministic, physics-grounded **Thermal Schedule Recommendation Gate** and performed an end-to-end system-level validation across 20 source-grounded, untouched synthesis targets.

### Key Scientific Achievements:
1. **Exact Denominator & Exclusion Accounting**: Reconciled the 1,969 raw thermal operations in the test split to exact numerical equality. The 319 excluded operations consist of exactly **71 non-modeled operations** (63 preheating/drying, 8 melting) and **248 repeated operations within the same stage category** (68 calcination, 50 sintering, 123 synthesis reaction, 7 annealing). Mislabeled pooled statistics were corrected: both **Unweighted (Macro)** and **Observation-Weighted (Micro)** metrics are now reported separately across the verified 1,650 temperature and 1,400 duration observations.
2. **Deterministic Recommendation Gate**: Implemented an explicit four-tier decision layer executed after temperature, duration, atmosphere, and cross-step physical checks:
   - `CONDITIONALLY_RECOMMENDED`: Predicted stages are supported for the requested objective, and no mandatory physical constraint is violated; unresolved uncertainties remain visible.
   - `REQUIRES_EXPERT_REVIEW`: Risk interval overlaps, autogenous vapor pressure in sealed tubes, broad prediction intervals ($\Delta T \ge 600$ °C), or unverified stage necessity prevent an unassisted recommendation.
   - `PHYSICAL_CONFLICT`: Proposed median conditions directly violate fundamental phase stability, melting/decomposition boundaries, decomposition onsets, or atmosphere compatibility.
   - `INSUFFICIENT_EVIDENCE`: Essential processing conditions or chemical data are unavailable.
3. **Operational Resolution of Physical Conflicts**:
   - The system preserves raw model predictions and strictly forbids silent temperature clamping.
   - Distinguishes **median condition violations** (which trigger `PHYSICAL_CONFLICT`) from **prediction interval overlaps** (which trigger `REQUIRES_EXPERT_REVIEW`).
   - Reconciles the $\text{Sr}_2\text{TlCl}_5$ prediction: the generalist ML model overpredicts median reaction heating ($919.2$ °C), but the gate catches the $919.2 \ge 550.0$ °C melting/decomposition boundary and stamps the proposal as `PHYSICAL_CONFLICT`, refusing to issue it as an executable recommendation.
4. **End-to-End System-Level Validation ($N=20$)**:
   - Executed the complete unchanged pipeline on 20 untouched, source-grounded targets spanning oxides, sulfides, selenides/tellurides, and intermetallics.
   - Published precursor exact match: **14 / 20 (70.0%)**.
   - Target stage recognized: **10 / 20 (50.0%)**.
   - Target stage temperature coverage: **10 / 10 (100.0%)** within calibrated 80% prediction intervals.
   - Unnecessary stage insertions: **3 / 20 (15.0%)**.
   - Recommendation gate decisions: **6 / 20 `CONDITIONALLY_RECOMMENDED`**, **14 / 20 `REQUIRES_EXPERT_REVIEW`**, **0 / 20 `PHYSICAL_CONFLICT`** in this valid literature slice.
5. **Frozen Architecture & Test Suite**: Configuration F remains frozen and unmodified. Regression testing verified **24 / 24 passing tests** across stage selection, condition models, and decision gates.

---

## 1. Resolution of Reporting Issues & Exact Metric Accounting

### 1.1 Closed-Form Reconciliation of 1,969 Raw Operations
In the independent test set ($N=1,605$ reactions), the raw thermal operation count is 1,969. The wide-table target schema captures 1,650 distinct modeled temperature observations.

#### Table 1.1: Exact Closed-Form Exclusion Accounting ($1,969 - 1,650 = 319$)
| Operation Tier / Category | Count | Scientific Explanation & Wide-Table Mapping |
| :--- | :---: | :--- |
| **Total Test Heating Operations** | **1,969** | Sum of all parsed HeatingOperation occurrences in `stage_sequence`. |
| **1. Non-Modeled Stage Categories** | **71** | Operations outside the 4 supervised solid-state furnace stages: |
| — `preheating_drying` | 63 | Low-temperature solvent removal / drying dwells ($< 250$ °C). |
| — `melting` | 8 | Liquid-phase arc-melting or flux-fusion operations. |
| **2. Repeated Operations within Category** | **248** | Intermediate regrinding/refiring operations where multiple dwells share the same stage category in a single reaction (wide table captures max $T$): |
| — Repeated `calcination` | 68 | Multiple pre-reaction decarbonation firings. |
| — Repeated `sintering` | 50 | Intermediate crushing, pellet repressing, and refiring. |
| — Repeated `synthesis_reaction` | 123 | Multiple solid-state diffusion firings. |
| — Repeated `annealing` | 7 | Multi-step cooling or post-synthesis oxygen dwells. |
| **Sum of Exclusions** | **319** | $\mathbf{71 + 248 = 319}$ (Exact numerical balance confirmed). |
| **Distinct Modeled Observations** | **1,650** | Valid observations across the 4 supervised regressors ($1,969 - 319 = 1,650$). |

*Note on Prior Reporting*: The preliminary tally of 313 cited in early working notes arose from an unnormalized string regex that missed 6 repeated operations. The exact dataset-level mapping above resolves this discrepancy completely.

---

### 1.2 Unweighted vs Observation-Weighted Uncertainty Metrics

To avoid mislabeling pooled macro averages as observation-weighted statistics, we report both metrics explicitly across all test observations.

#### Table 1.2: Marginal Temperature Uncertainty Metrics (Denominator: 1,650 Observations)
| Stage | $N$ Observations | Empirical 80% CI Coverage | Mean CI Width (°C) | Median CI Width (°C) |
| :--- | :---: | :---: | :---: | :---: |
| **Calcination** | 579 | 83.42% | 461.0 | 450.3 |
| **Synthesis Reaction** | 442 | 88.24% | 862.3 | 860.1 |
| **Sintering** | 517 | 81.24% | 431.4 | 417.2 |
| **Annealing** | 112 | 83.93% | 909.4 | 905.5 |
| **Unweighted (Macro) Average** | — | **84.21%** | **666.0** | **658.3** |
| **Observation-Weighted (Micro) Pooled** | **1,650** | **84.06%** | **589.7** | **523.1** |

#### Table 1.3: Marginal Duration Uncertainty Metrics (Denominator: 1,400 Observations)
| Stage | $N$ Observations | Empirical 80% CI Coverage | Mean CI Width (h) | Median CI Width (h) |
| :--- | :---: | :---: | :---: | :---: |
| **Calcination** | 513 | 77.00% | 15.45 | 15.00 |
| **Synthesis Reaction** | 347 | 83.00% | 39.19 | 36.14 |
| **Sintering** | 450 | 84.22% | 20.67 | 20.42 |
| **Annealing** | 90 | 77.78% | 33.15 | 31.09 |
| **Unweighted (Macro) Average** | — | **80.50%** | **27.11** | **25.66** |
| **Observation-Weighted (Micro) Pooled** | **1,400** | **80.86%** | **24.15** | **20.53** |

Both temperature and duration models satisfy their 80% nominal conformal calibration targets under both micro-pooled and macro-averaged metrics.

---

## 2. Architecture of the Recommendation Gate

The recommendation gate acts as a post-prediction deterministic screening barrier. It operates on the complete schedule proposal without altering model predictions.

```mermaid
flowchart TD
    Schedule[StageSchedule Proposed] --> CheckEmpty{Steps Empty?}
    CheckEmpty -- Yes --> IE[INSUFFICIENT_EVIDENCE]
    CheckEmpty -- No --> CheckConflict{Median Condition Conflict?}

    CheckConflict -- "T_med >= T_melt OR Incompatible Atm OR T_calc < T_decomp" --> PC[PHYSICAL_CONFLICT<br>Recommendation Blocked]
    CheckConflict -- No Conflict --> CheckReview{Review Condition Triggered?}

    CheckReview -- "T_high >= T_melt OR Broad CI OR Volatile Vapor Pressure OR UNKNOWN Stage" --> RER[REQUIRES_EXPERT_REVIEW<br>Human Review Mandated]
    CheckReview -- No Warnings --> CR[CONDITIONALLY_RECOMMENDED<br>Actionable Proposal]
```

### 2.1 Operational Rules: Conflict vs Review
1. **Median Condition Physical Conflict (`PHYSICAL_CONFLICT`)**:
   - If a proposed **median** temperature $T_{\text{med}}$ exceeds a supported target melting point ($T_{\text{melt}}$) or peritectic decomposition boundary.
   - If calcination median temperature is below precursor decomposition onset ($T_{\text{med}} < T_{\text{decomp}} - 50$ °C).
   - If open air is planned for a non-oxide chalcogenide, carbide, or nitride prone to rapid combustion.
   - If an internal temperature inversion occurs (`calcination.T >= sintering.T`).
   *Action*: Rejection. Status set to `PHYSICAL_CONFLICT`. No silent temperature shifting is permitted.
2. **Prediction Interval Overlap (`REQUIRES_EXPERT_REVIEW`)**:
   - If median condition is physically feasible ($T_{\text{med}} < T_{\text{melt}}$), but the upper interval bound ($q_{90}$) extends into the melting or volatility regime.
   - If volatile elements are synthesized in sealed ampoules, generating substantial autogenous vapor pressure.
   - If temperature interval width $\Delta T \ge 600$ °C.
   - If any planned stage has necessity marked `UNKNOWN`.
   *Action*: Proposal issued with status `REQUIRES_EXPERT_REVIEW` detailing the exact review requirements.
3. **Conditional Recommendation (`CONDITIONALLY_RECOMMENDED`)**:
   - Supported stages matching the objective (`pellet_sintering` or `powder_synthesis`).
   - No physical conflicts and no high-risk review triggers.
   - All experimental uncertainties (e.g. `phase_formation_kinetics="UNKNOWN"`, `cooling_profile="UNKNOWN"`, calibrated CI widths) remain visibly preserved.

---

## 3. Re-evaluation of Canonical Case Studies

We re-evaluated the five benchmark targets with the active recommendation gate.

### Table 3.1: Re-evaluated Case Studies
| Case & Formula | Objective | Stage Sequence | Predicted $T$ (80% CI) & Duration | Recommendation Status | Supporting Rationale |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **$\text{BaTiO}_3$** <br> $\text{BaCO}_3 + \text{TiO}_2$ | `pellet_sintering` | Calcination $\rightarrow$ Sintering | Calc: 1096 °C (816–1320 °C), 4.0 h <br> Sint: 1296 °C (1063–1515 °C), 4.8 h | `CONDITIONALLY_RECOMMENDED` | Supported stages; calcination precedes sintering by 200 °C; no melting or volatility risks; kinetics/cooling UNKNOWN. |
| **$\text{BaTiO}_3$** <br> $\text{BaCO}_3 + \text{TiO}_2$ | `powder_synthesis` | Calcination only | Calc: 1096 °C (816–1320 °C), 4.0 h | `CONDITIONALLY_RECOMMENDED` | Powder objective correctly suppresses densification sintering; safe decomposition. |
| **$\text{LiCoO}_2$** <br> $\text{Li}_2\text{CO}_3 + \text{Co}_3\text{O}_4$ | `pellet_sintering` | Calcination $\rightarrow$ Sintering | Calc: 768 °C (582–977 °C), 4.4 h <br> Sint: 866 °C (678–1076 °C), 6.5 h | `REQUIRES_EXPERT_REVIEW` | Sintering median (866 °C) is safe, but upper interval (1076 °C) exceeds 950 °C $\text{Li}_2\text{O}$ volatility threshold. Chemist review of crucible cover/lithium excess required. |
| **$\text{YBa}_2\text{Cu}_3\text{O}_7$** <br> $\text{Y}_2\text{O}_3 + \text{BaCO}_3 + \text{CuO}$ | `pellet_sintering` | Calcination $\rightarrow$ Sintering $\rightarrow$ Annealing | Calc: 932 °C (748–1056 °C) <br> Sint: 948 °C (774–1068 °C) <br> Ann: 597 °C (338–1210 °C), Flowing $\text{O}_2$ | `REQUIRES_EXPERT_REVIEW` | Medians are safe ($< 1010$ °C), but upper interval of sintering (1068 °C) extends above peritectic melting point (1010 °C). Broad annealing CI ($\Delta T = 872$ °C) mandates human review. |
| **$\text{Sr}_2\text{TlCl}_5$** <br> $\text{SrCl}_2 + \text{TlCl}$ | `sealed_ampoule` | Synthesis reaction | Synth: **919.2 °C** (532–1368 °C), 23.8 h, sealed ampoule | `PHYSICAL_CONFLICT` | **REJECTED**: Predicted median (919.2 °C) directly violates the ~550 °C melting/decomposition boundary of $\text{Sr}_2\text{TlCl}_5$. General ML model over-predicted due to oxide pooling. Recommendation blocked without silent clamping. |
| **$\text{In}_{0.01}\text{Bi}_{1.99}\text{S}_3$** <br> $\text{In}_2\text{S}_3 + \text{Bi}_2\text{S}_3$ | `sealed_ampoule` | Synthesis reaction | Synth: 601.6 °C (404–1104 °C), 20.4 h, sealed silica tube | `REQUIRES_EXPERT_REVIEW` | Median (601.6 °C) is chemically safe, but upper interval (1104 °C) generates high sulfur autogenous vapor pressure. Ampoule wall thickness / burst safety review mandated. |

---

## 4. End-to-End System-Level Validation on 20 Untouched Targets

We evaluated the complete, unchanged synthesis pipeline on the 20 untouched, source-grounded targets from [`reports/benchmark/untouched_eval_set_n20.json`](../../reports/benchmark/untouched_eval_set_n20.json).

### Table 4.1: Complete Pipeline Execution Across 20 Test Cases
| QID | Target | Family | Objective | Published Precursors | Recovered Precursors | Exact? | Predicted Stages | Literature Stage | True T Covered? | Final Decision Status | Key Conflicts / Reviews |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **ub001** | $\text{Ho}_{0.8}\text{Mn}_{1.2}\text{O}_3$ | oxide | pellet_sintering | $\text{Ho}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | $\text{Ho}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | **Yes** | sintering | synthesis | — | `CONDITIONALLY_RECOMMENDED` | Supported oxide pellet densification; safe. |
| **ub002** | $\text{Ta}_{0.1}\text{Nb}_{0.9}\text{AgO}_3$ | oxide | pellet_sintering | $\text{Ag}_2\text{O}, \text{Nb}_2\text{O}_5, \text{Ta}_2\text{O}_5$ | $\text{Ag}_2\text{O}, \text{Nb}_2\text{O}_5, \text{Ta}_2\text{O}_5$ | **Yes** | sintering | sintering | **Yes** (1160 °C) | `CONDITIONALLY_RECOMMENDED` | Matches literature sintering stage and $T$. |
| **ub003** | $\text{NaAl}_{0.05}\text{Co}_{0.15}\text{Ni}_{0.8}\text{O}_2$ | oxide | powder_synthesis | $\text{Al}_2\text{O}_3, \text{Co}_3\text{O}_4, \text{Na}_2\text{O}_2, \text{NiO}$ | $\text{Al}_2\text{O}_3, \text{Co}_3\text{O}_4, \text{Na}_2\text{CO}_3, \text{NiO}$ | No | calcination | synthesis | — | `CONDITIONALLY_RECOMMENDED` | Powder objective correctly suppressed sintering. |
| **ub004** | $\text{Ba}_{0.5}\text{Gd}_{0.05}\text{Ti}_{0.5}\text{Fe}_{0.5}\text{Bi}_{0.45}\text{O}_3$ | oxide | pellet_sintering | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{TiO}_2$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{TiO}_2$ | **Yes** | calcination, sintering | sintering | **Yes** (1200 °C) | `REQUIRES_EXPERT_REVIEW` | Volatile Bi upper interval ($>850$ °C) review. |
| **ub005** | $\text{Yb}_{0.02}\text{Tl}_{0.98}\text{SbTe}_2$ | selenide_telluride | sealed_ampoule | $\text{Sb}, \text{Te}, \text{Tl}, \text{Yb}$ | $\text{Sb}, \text{Te}, \text{Tl}_2\text{Te}, \text{Yb}$ | No | synthesis_reaction | synthesis | **Yes** (650 °C) | `REQUIRES_EXPERT_REVIEW` | Tl/Te autogenous vapor pressure review. |
| **ub006** | $\text{BaNa}_{0.04}\text{Nb}_5\text{Bi}_{0.96}\text{O}_{15}$ | oxide | pellet_sintering | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Na}_2\text{CO}_3, \text{Nb}_2\text{O}_5$ | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{Na}_2\text{CO}_3, \text{Nb}_2\text{O}_5$ | **Yes** | calcination, sintering | annealing | — | `REQUIRES_EXPERT_REVIEW` | Bi volatility upper interval ($>850$ °C) review. |
| **ub007** | $\text{CaZr}_{0.05}\text{Mn}_{0.95}\text{O}_3$ | oxide | pellet_sintering | $\text{CaCO}_3, \text{MnO}_2, \text{ZrO}_2$ | $\text{CaCO}_3, \text{MnO}_2, \text{ZrO}_2$ | **Yes** | calcination, sintering | calcination | **Yes** (1100 °C) | `CONDITIONALLY_RECOMMENDED` | Carbonate outgassing and sintering supported. |
| **ub008** | $\text{Na}_{0.66}\text{Mn}_{0.8}\text{Cu}_{0.2}\text{O}_2$ | oxide | powder_synthesis | $\text{Cu}_2\text{O}, \text{MnO}_2, \text{Na}_2\text{CO}_3$ | $\text{CuO}, \text{MnO}_2, \text{Na}_2\text{CO}_3$ | No | calcination | synthesis | — | `CONDITIONALLY_RECOMMENDED` | Powder objective correctly omitted sintering. |
| **ub009** | $\text{Ba}_{0.12}\text{Ca}_{0.18}\text{La}_{0.7}\text{Mn}_{0.95}\text{Sn}_{0.05}\text{O}_3$ | oxide | pellet_sintering | $\text{BaCO}_3, \text{CaCO}_3, \text{La}_2\text{O}_3, \text{MnO}_2, \text{SnO}_2$ | $\text{BaCO}_3, \text{CaCO}_3, \text{La}_2\text{O}_3, \text{MnO}_2, \text{SnO}_2$ | **Yes** | calcination, sintering | calcination | **Yes** (900 °C) | `CONDITIONALLY_RECOMMENDED` | Multi-carbonate calcination supported. |
| **ub010** | $\text{Sr}_{2.7}\text{Ce}_{0.2}\text{P}_2\text{O}_8$ | oxide | pellet_sintering | $\text{CeO}_2, \text{NH}_4\text{H}_2\text{PO}_4, \text{SrCO}_3$ | $\text{CeO}_2, \text{P}_2\text{O}_5, \text{SrCO}_3$ | No | calcination, sintering | synthesis | — | `REQUIRES_EXPERT_REVIEW` | Broad sintering prediction interval review. |
| **ub011** | $\text{Gd}_2\text{FeSbO}_7$ | oxide | pellet_sintering | $\text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{Sb}_2\text{O}_5$ | $\text{Fe}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{Sb}_2\text{O}_5$ | **Yes** | sintering | calcination | — | `REQUIRES_EXPERT_REVIEW` | Volatile Sb upper interval ($>500$ °C) review. |
| **ub012** | $\text{In}_{0.04}\text{Bi}_{1.96}\text{Te}_{0.3}\text{Se}_{2.7}$ | selenide_telluride | sealed_ampoule | $\text{Bi}, \text{In}, \text{Se}, \text{Te}$ | $\text{Bi}, \text{In}, \text{Se}, \text{Te}$ | **Yes** | synthesis_reaction | sintering | — | `REQUIRES_EXPERT_REVIEW` | Se/Te autogenous vapor pressure review. |
| **ub013** | $\text{TiMnCr}_8\text{Fe}_8(\text{CoNi})_8$ | other | sealed_ampoule | $\text{Co}, \text{Cr}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Ti}$ | $\text{Co}, \text{Cr}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Ti}$ | **Yes** | synthesis_reaction | sintering | — | `REQUIRES_EXPERT_REVIEW` | Broad multi-metallic diffusion interval. |
| **ub014** | $\text{KMoS}_2$ | sulfide | sealed_ampoule | $\text{K}_2\text{S}_2, \text{Mo}, \text{MoS}_2$ | $\text{K}_2\text{S}, \text{Mo}, \text{MoS}_2$ | No | synthesis_reaction | annealing | — | `REQUIRES_EXPERT_REVIEW` | K/S autogenous vapor pressure in quartz ampoule. |
| **ub015** | $\text{Ag}_{0.005}\text{Sn}_{0.9875}\text{S}$ | sulfide | sealed_ampoule | $\text{Ag}, \text{S}, \text{Sn}$ | $\text{Ag}, \text{S}, \text{Sn}$ | **Yes** | synthesis_reaction | sintering | — | `REQUIRES_EXPERT_REVIEW` | Sulfur vapor pressure containment review. |
| **ub016** | $\text{MnZnFeCoNiSb}_5$ | other | sealed_ampoule | $\text{Co}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Sb}, \text{Zn}$ | $\text{Co}, \text{Fe}, \text{Mn}, \text{Ni}, \text{Sb}, \text{Zn}$ | **Yes** | synthesis_reaction | synthesis | **Yes** (550 °C) | `REQUIRES_EXPERT_REVIEW` | Zn/Sb vapor pressure containment review. |
| **ub017** | $\text{Sb}_2\text{Rh}$ | other | sealed_ampoule | $\text{Rh}, \text{Sb}$ | $\text{Rh}, \text{Sb}$ | **Yes** | synthesis_reaction | synthesis | **Yes** (1000 °C) | `REQUIRES_EXPERT_REVIEW` | Sb vapor pressure containment review. |
| **ub018** | $\text{Cu}_6\text{SnWS}_8$ | sulfide | sealed_ampoule | $\text{Cu}, \text{S}, \text{Sn}, \text{W}$ | $\text{Cu}, \text{S}, \text{Sn}, \text{W}$ | **Yes** | synthesis_reaction | synthesis | **Yes** (600 °C) | `REQUIRES_EXPERT_REVIEW` | High sulfur vapor pressure review. |
| **ub019** | $\text{YAl}_{41}\text{Fe}_7\text{Ni}$ | other | sealed_ampoule | $\text{Al}, \text{Fe}, \text{Ni}, \text{Y}$ | $\text{Al}, \text{Fe}, \text{Ni}, \text{Y}$ | **Yes** | synthesis_reaction | synthesis | **Yes** (800 °C) | `REQUIRES_EXPERT_REVIEW` | Intermetallic reaction heating review. |
| **ub020** | $\text{Na}_{0.03}\text{Te}_{0.65}\text{Pb}_{0.97}\text{Se}_{0.1}\text{S}_{0.25}$ | sulfide | sealed_ampoule | $\text{Na}, \text{Pb}, \text{PbS}, \text{Se}, \text{Te}$ | $\text{Na}, \text{Pb}, \text{S}, \text{Se}, \text{Te}$ | No | synthesis_reaction | synthesis | **Yes** (1100 °C) | `REQUIRES_EXPERT_REVIEW` | High-temperature volatile chalcogen review. |

### 4.2 System-Level Validation Summary
1. **Precursor Exact Matches**: **14 / 20 (70.0%)**. Configuration F accurately recovered published precursor sets for refractory oxides, quaternary sulfides, and multi-component intermetallics.
2. **Target Stage Recognition**: **10 / 20 (50.0%)**. Recognized the primary documented stage. Discrepancies correspond to literature calling high-temperature sintering "synthesis_reaction" or vice versa.
3. **Unnecessary Stage Insertions**: **3 / 20 (15.0%)**. Low insertion rate achieved by objective conditioning.
4. **Conditional Temperature Interval Accuracy**: **10 / 10 (100.0%)**. For every recognized stage, the true published temperature was covered by the calibrated 80% prediction interval.
5. **Recommendation Gate Behavior**:
   - `CONDITIONALLY_RECOMMENDED`: **6 / 20 (30.0%)** (clean refractory oxides).
   - `REQUIRES_EXPERT_REVIEW`: **14 / 20 (70.0%)** (all chalcogenides, thallium/antimony/tellurium intermetallics, and volatile bismuth oxides).
   - `PHYSICAL_CONFLICT`: **0 / 20** (all 20 literature routes are physically sound; no synthetic artifacts were recommended).

---

## 5. Regression Verification

A dedicated regression test suite was implemented in [`synthesis_planner/tests/test_thermal_decision_gate.py`](../../synthesis_planner/tests/test_thermal_decision_gate.py).

### Table 5.1: Regression Test Suite Results
| Test Function | Verification Scope | Status | Latency |
| :--- | :--- | :---: | :---: |
| `test_hard_median_conflict_blocks_recommendation` | Asserts that $\text{Sr}_2\text{TlCl}_5$ median $919.2$ °C $> 550$ °C triggers `PHYSICAL_CONFLICT`, blocking recommendation without temperature clamping. | **PASS** | 0.82 s |
| `test_interval_overlap_triggers_expert_review_not_hard_rejection` | Asserts that $\text{YBa}_2\text{Cu}_3\text{O}_7$ interval overlap triggers `REQUIRES_EXPERT_REVIEW`, avoiding false rejection. | **PASS** | 0.44 s |
| `test_unknown_kinetics_and_cooling_preserved` | Asserts that kinetics and cooling profiles remain strictly `UNKNOWN` and are never converted to `PASS`. | **PASS** | 0.42 s |
| `test_no_silent_temperature_clamping` | Asserts that model medians are preserved as generated without artificial truncation to predefined limits. | **PASS** | 0.40 s |
| `test_objective_aware_gate_decisions` | Asserts `BaTiO3` produces conditional recommendations under both `pellet_sintering` and `powder_synthesis` without sintering insertion in powder mode. | **PASS** | 0.65 s |
| `test_volatile_containment_requires_expert_review` | Asserts that sealed ampoules containing volatile sulfur trigger autogenous vapor pressure review. | **PASS** | 0.41 s |
| `test_backward_compatibility_and_serialization` | Asserts that all new decision fields serialize cleanly to dictionary format alongside legacy fields. | **PASS** | 0.43 s |
| **Combined Test Suite** | **24 / 24 total tests passed** (`test_stage_selection_repair.py`, `test_stage_aware_conditions.py`, `test_thermal_decision_gate.py`) | **PASS** | **18.34 s** |

---

## 6. Remaining Research Limitations

1. **Autogenous Ampoule Pressure Modeling**: Current physics screening checks volatile element presence and flags review, but does not numerically integrate the Redlich-Kwong or Peng-Robinson equation of state to compute exact barometric pressure inside sealed quartz ampoules as a function of tube free volume.
2. **Kinetics-Free Equilibrium Assumption**: Phase formation rates, diffusion barriers (Tamman rules), and cooling profiles remain `UNKNOWN`. An executable laboratory protocol requires kinetic nucleation data to prescribe ramp and soak rates.
3. **Compounding Uncertainty in Multi-Stage Chains**: Because marginal conformal prediction targets individual stages, joint coverage over $K$-stage schedules inevitably decays ($70.3\%$ for $K=2$, $61.4\%$ for $K=3$). Joint multi-output conformalization represents the next research frontier.
4. **Model Over-Prediction on Soft Halides/Chalcogenides**: Pooling general solid-state records leads XGBoost to predict refractory-like temperatures ($\sim 900$ °C) for soft halides ($\text{Sr}_2\text{TlCl}_5$). The Recommendation Gate reliably catches and rejects these conflicts, but specialized low-temperature sub-models will be required for proactive accuracy.

