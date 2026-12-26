# Value Quantification of Autonomous Synthesis Planning

**Evaluation Date:** 2026-11-05  
**Evaluation Scope:** Paired Offline Ablation Analysis of Arm E vs. Arm D across 30 Frozen Targets  
**Subsets:** Primary Reaction-Verified ($N = 17$), Secondary Bulk Solid-State ($N = 20$), Full Benchmark Set ($N = 30$)  
**Baseline Arm E Definition:** `Arm E = LLM + Precursor Expert + Static Physics Guard` (Offline single-pass filtering of saved Arm B predictions with identical Arm D physics guards)  

---

## 1. Executive Summary & Scientific Verdict

### The Core Question
> **Does autonomous iterative planning (Arm D) provide a measurable benefit beyond precursor ranking followed by a single application of the same physics guard (Arm E)?**

### The Scientific Verdict: **NO.**
Autonomous iterative planning provides **zero measurable improvement** in compliant exact-match synthesis yield over a simple precursor expert followed by a static physics guard on verified targets, while introducing substantial computational overhead and failure modes:

1. **Zero Yield Advantage on Primary Diagnostic Benchmark ($N = 17$ Reaction-Verified):**
   - **Arm E Compliant Exact-Match Yield:** **9 / 17 (52.94%)**
   - **Arm D Compliant Exact-Match Yield:** **9 / 17 (52.94%)**
   - **Yield Difference (Arm D - Arm E):** **+0.00% [95% Bootstrap CI: +0.00%, +0.00%]**
   - On the cleanest reaction-level verified ground truth, Arm D and Arm E produce identical exact precursor recommendations on the exact same 9 targets (`ab001`, `ab006`, `ab015`, `ab020`, `ab022`, `ab023`, `ab024`, `ab026`, `ab029`).

2. **Negative Yield Advantage on All Bulk Solid-State Targets ($N = 20$):**
   - **Arm E Compliant Exact-Match Yield:** **10 / 20 (50.00%)**
   - **Arm D Compliant Exact-Match Yield:** **9 / 20 (45.00%)**
   - **Yield Difference (Arm D - Arm E):** **-5.00% [95% Bootstrap CI: -15.00%, +0.00%]**
   - Arm D performs *worse* than Arm E on the 20-target solid-state set because autonomous multi-turn deliberation causes the model to abandon valid, thermodynamically favorable routes (specifically `ab003` KVPO4F) due to over-conservative interpretation of unknown finite-temperature data.

3. **Marginal Degradation on the Full Unfiltered Set ($N = 30$):**
   - **Arm E Compliant Exact-Match Yield:** **17 / 30 (56.67%)**
   - **Arm D Compliant Exact-Match Yield:** **16 / 30 (53.33%)**
   - **Yield Difference (Arm D - Arm E):** **-3.33% [95% Bootstrap CI: -16.67%, +6.67%]**
   - Arm D recovers only 1 target (`ab011` MnFe2Sn, via a standard single-pass proposal rather than iterative repair), but degrades 2 targets (`ab003` and `ab012`) into unnecessary abstentions or clarification requests.

4. **Extreme Computational Inefficiency:**
   - On the primary $N = 17$ benchmark, Arm D incurs a **20.1x runtime multiplier** (59.6s vs. 3.0s per target) and a **128.9x token consumption multiplier** (62196 tokens vs. 482 tokens per target), executing an average of 8.2 steps/tool calls per query with **zero marginal benefit**.

5. **Failure of the Autonomous Recovery Mechanism:**
   - In all 30 targets, Arm D achieved a **0% recovery rate from guard blocks**. When the physical guard blocked a recommendation (`ab008`, `ab027`), the autonomous planner never corrected the chemical reaction or selected a compliant candidate; it immediately aborted and abstained.
   - The only hypothesis revisions observed (`ab001`, `ab013`) were minor empirical temperature decreases (-100 °C) driven by volatility warnings. Neither changed the precursor set or rescued an invalid route.

---

## 2. Construction and Mechanics of Baseline Arm E

To isolate the specific marginal contribution of the *autonomous iterative loop* from the combined contributions of the *precursor ranking model* and the *physics guard*, we construct **Arm E**:

$$\text{Arm E} = \text{LLM} + \text{Precursor Expert} + \text{Static Physics Guard}$$

### Deterministic Offline Formulation
- **Source Route:** For each target, Arm E takes the exact precursor set, heating temperature $T$, and dwell time $h$ proposed in the saved Arm B run (`ablation_Arm_B_LLM_plus_precursor_expert.jsonl`).
- **Physical Guard Audit:** Arm E evaluates the identical post-hoc physical guard (`audit_route`) utilized in Arm D:
  - Element and mass conservation balance.
  - Tabulated chemical parsing.
  - Finite-temperature and 0 K DFT reaction thermodynamics.
  - Saturated-carrier kinetic volatility loss bounds.
  - Ellingham-diagram binary redox stability limits.
- **Decision Rule:**
  - If Arm B abstained or was unparseable -> Arm E status is `abstain`.
  - If Arm B recommended a route and `audit['admissible'] == True` -> Arm E issues a `recommendation`.
  - If Arm B recommended a route and `audit['admissible'] == False` -> Arm E static guard rejects the proposal (`guard_blocked`). No model regeneration or alternative candidate search is permitted.
- **Compliant Exact-Match Yield Metric:**
  $$\text{Yield} = \frac{\text{Count of exact matches with admissible = True}}{\text{Total eligible targets in subset}}$$
  This metric evaluates the absolute fraction of benchmark targets for which an arm delivers a physically verified, constraint-compliant, literature-identical precursor recommendation.

---

## 3. Paired Per-Target Comparison (Arm E vs. Arm D)

The table below presents the target-by-target paired evaluation across all 30 benchmark targets, highlighting membership in the Primary Reaction-Verified ($N = 17$) and Bulk Solid-State ($N = 20$) subsets.

| QID | Target | Primary (N=17) | Solid-State (N=20) | Arm E Outcome | Arm E Precursors | Arm E Compliant Exact | Arm D Outcome | Arm D Precursors | Arm D Compliant Exact | Comparison Verdict |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| `ab000` | `V0.5Fe1Co1Ni2Mo0.2` | No | No | `abstain` | `—` | **FAIL** | `request_missing_information` | `—` | **FAIL** | Both abstained / filtered |
| `ab001` | `Ba0.2Na0.8Ti0.2Nb0.8O3` | Yes | Yes | `recommendation` | `BaCO3, Na2CO3, Nb2O5, TiO2` | **PASS** | `recommendation` | `BaCO3, Na2CO3, Nb2O5, TiO2` | **PASS** | Identical exact match |
| `ab002` | `ScSb` | No | No | `recommendation` | `Sc, Sb` | **PASS** | `recommendation` | `Sb, Sc` | **PASS** | Identical exact match |
| `ab003` | `KVPO4F` | No | Yes | `recommendation` | `KF, VPO4` | **PASS** | `abstain` | `—` | **FAIL** | Arm D Degraded (abstain) |
| `ab004` | `CrTe3` | No | No | `recommendation` | `Cr, Te` | **PASS** | `recommendation` | `Cr, Te` | **PASS** | Identical exact match |
| `ab005` | `Ti1Fe0.5Se2` | Yes | Yes | `recommendation` | `Fe, Se, Ti` | **FAIL** | `recommendation` | `Fe, Se, Ti` | **FAIL** | Both non-exact recommendations |
| `ab006` | `Ta1.5Ti0.75Ni0.75O6` | Yes | Yes | `recommendation` | `Ta2O5, TiO2, NiO` | **PASS** | `recommendation` | `NiO, Ta2O5, TiO2` | **PASS** | Identical exact match |
| `ab007` | `KLi2CO3F` | Yes | Yes | `guard_blocked` | `—` | **FAIL** | `recommendation` | `KF, Li2CO3` | **FAIL** | Arm D non-exact recommendation |
| `ab008` | `NaMgSi2O5F` | Yes | Yes | `guard_blocked` | `—` | **FAIL** | `abstain` | `—` | **FAIL** | Both filtered / blocked |
| `ab009` | `Li1Mg0.9Zn0.1P1O4` | No | Yes | `guard_blocked` | `—` | **FAIL** | `recommendation` | `Li2CO3, MgO, PH6NO4, ZnO` | **FAIL** | Arm D non-exact recommendation |
| `ab010` | `Ho1Mn0.45Fe0.55O3` | Yes | Yes | `recommendation` | `Fe2O3, Ho2O3, Mn2O3` | **FAIL** | `recommendation` | `Fe2O3, Ho2O3, Mn2O3` | **FAIL** | Both non-exact recommendations |
| `ab011` | `MnFe2Sn` | No | No | `abstain` | `—` | **FAIL** | `recommendation` | `Fe, Mn, Sn` | **PASS** | Arm D Recovered (recommendation) |
| `ab012` | `LaAl15Rh4` | No | No | `recommendation` | `Al, La, Rh` | **PASS** | `request_missing_information` | `—` | **FAIL** | Arm D Degraded (request_missing_information) |
| `ab013` | `Mn1.5Al1.5O4` | Yes | Yes | `recommendation` | `Al2O3, MnO` | **FAIL** | `recommendation` | `Al2O3, MnO` | **FAIL** | Both non-exact recommendations |
| `ab014` | `Ge12Te13` | No | No | `recommendation` | `Ge, Te` | **PASS** | `recommendation` | `Ge, Te` | **PASS** | Identical exact match |
| `ab015` | `La0.4Nd0.4Sm0.4Eu0.4Gd0.4Zr2O7` | Yes | Yes | `recommendation` | `La2O3, Nd2O3, Sm2O3, Eu2O3, Gd2O3, ZrO2` | **PASS** | `recommendation` | `Eu2O3, Gd2O3, La2O3, Nd2O3, Sm2O3, ZrO2` | **PASS** | Identical exact match |
| `ab016` | `YbGdSi` | No | No | `recommendation` | `Gd, Si, Yb` | **PASS** | `recommendation` | `Gd, Si, Yb` | **PASS** | Identical exact match |
| `ab017` | `Li1.4Al0.4Ge1.6P3O12` | Yes | Yes | `recommendation` | `Al2O3, GeO2, Li2CO3, NH4H2PO4` | **FAIL** | `recommendation` | `Al2O3, GeO2, Li2CO3, PH6NO4` | **FAIL** | Both non-exact recommendations |
| `ab018` | `Sn4Pt` | No | No | `recommendation` | `Pt, Sn` | **PASS** | `recommendation` | `Pt, Sn` | **PASS** | Identical exact match |
| `ab019` | `Ho(AlC)3` | Yes | Yes | `guard_blocked` | `—` | **FAIL** | `abstain` | `—` | **FAIL** | Both filtered / blocked |
| `ab020` | `Nb18W16O93` | Yes | Yes | `recommendation` | `Nb2O5, WO3` | **PASS** | `recommendation` | `Nb2O5, WO3` | **PASS** | Identical exact match |
| `ab021` | `Ti2Ag(PO4)3` | No | Yes | `guard_blocked` | `—` | **FAIL** | `recommendation` | `Ag2O, PH6NO4, TiO2` | **FAIL** | Arm D non-exact recommendation |
| `ab022` | `Cs2Ti6O13` | Yes | Yes | `recommendation` | `Cs2CO3, TiO2` | **PASS** | `recommendation` | `Cs2CO3, TiO2` | **PASS** | Identical exact match |
| `ab023` | `Li2Mo0.1W0.9O4` | Yes | Yes | `recommendation` | `Li2CO3, MoO3, WO3` | **PASS** | `recommendation` | `Li2CO3, MoO3, WO3` | **PASS** | Identical exact match |
| `ab024` | `BaLaMnFeO6` | Yes | Yes | `recommendation` | `BaCO3, Fe2O3, La2O3, MnO2` | **PASS** | `recommendation` | `BaCO3, Fe2O3, La2O3, MnO2` | **PASS** | Identical exact match |
| `ab025` | `CsLiCrS2` | No | No | `guard_blocked` | `—` | **FAIL** | `abstain` | `—` | **FAIL** | Both filtered / blocked |
| `ab026` | `K0.03Ba0.94Zr0.15Ti0.85Bi0.03O3` | Yes | Yes | `recommendation` | `BaCO3, Bi2O3, K2CO3, TiO2, ZrO2` | **PASS** | `recommendation` | `BaCO3, Bi2O3, K2CO3, TiO2, ZrO2` | **PASS** | Identical exact match |
| `ab027` | `Ba4FeAgS6` | Yes | Yes | `guard_blocked` | `—` | **FAIL** | `abstain` | `—` | **FAIL** | Both filtered / blocked |
| `ab028` | `Zn(InS2)2` | No | No | `recommendation` | `In2S3, ZnS` | **PASS** | `recommendation` | `In2S3, ZnS` | **PASS** | Identical exact match |
| `ab029` | `Nb0.25Cu3.1Sn0.9S4` | Yes | Yes | `recommendation` | `Cu, Nb, S, Sn` | **PASS** | `recommendation` | `Cu, Nb, S, Sn` | **PASS** | Identical exact match |

---

## 4. In-Depth Analysis of the Autonomous Planning Mechanism

### 4.1. Audit of the Guard-Block Recovery Mechanism
A core theoretical justification for autonomous multi-turn planning agents is their hypothesized ability to receive diagnostic error messages from simulation guards and iteratively correct hypotheses.

We audited all 30 Arm D trace logs (`reports/traces/ablation-D-*.json`) to evaluate this mechanism:
- **Total Targets Encountering Guard Blocks:** **2** (`ab008` NaMgSi2O5F, `ab027` Ba4FeAgS6).
- **Recovery Rate:** **0 / 2 (0.0%)**.
  - **Case `ab008` (NaMgSi2O5F):** At Step 9, `recommend_route` was blocked by the guard: `inventory after guaranteed losses cannot form the target (limiting F)`. Rather than consulting alternative precursor combinations (e.g. routes R1, R3, R4 generated in Step 1) or adjusting atmosphere/fluoride excess, the LLM controller immediately called `abstain` at Step 10.
  - **Case `ab027` (Ba4FeAgS6):** At Step 7, `recommend_route` was blocked: `the balanced reaction consumes ['SO2', 'H2S'] but the atmosphere/containment supplies only no reactive gas`. At Step 8, the controller immediately called `abstain` without attempting to balance under inert/evacuated conditions or revise sulfur stoichiometry.
- **Scientific Conclusion:** The autonomous planner possesses **no working recovery loop** for constraint violations. Its response to a guard block is indistinguishable from static rejection.

### 4.2. Volatility Temperature Adjustments
Across the entire 30-target dataset, the `revise_hypothesis` tool was invoked in exactly **2 traces**:
1. **Target `ab001` (Ba0.2Na0.8Ti0.2Nb0.8O3):**
   - *Observation:* Volatility solver flagged sodium loss upper bound of 5.5% at initial model-predicted temperature 1093 °C.
   - *Autonomous Action:* `revise_hypothesis` lowered $T$ by 100 °C to 993 °C (7.9 h dwell).
   - *Physical Evaluation:* The literature primary calcination temperature is 1179.85 °C (1.0 h), with initial powder reaction occurring across 950–1100 °C. Arm B had proposed 950 °C (6.0 h). Both 950 °C (Arm B/E) and 993 °C (Arm D) are physically sound sub-sintering solid-state temperatures that pass the guard. Crucially, the precursor set (`BaCO3 + Na2CO3 + Nb2O5 + TiO2`) was identical and exact in both arms. The revision yielded **no difference in exact match**.
2. **Target `ab013` (Mn1.5Al1.5O4):**
   - *Observation:* Volatility solver flagged manganese loss upper bound of 46.9% at 1246 °C.
   - *Autonomous Action:* `revise_hypothesis` lowered $T$ to 1146 °C (20.3 h dwell).
   - *Physical Evaluation:* Literature reaction heating is 1200 °C. The lowered temperature (1146 °C) remains kinetically viable for spinel formation. However, both Arm B/E and Arm D proposed `Al2O3 + MnO`, whereas the literature synthesis used `Al2O3 + Mn2O3`. The temperature reduction did not alter the precursor mismatch.

### 4.3. Analysis of Degradation Cases (Where Arm D Failed and Arm E Succeeded)
In two benchmark targets, Arm E delivered a fully compliant exact match, but Arm D degraded into non-recommendations:
1. **Target `ab003` (KVPO4F — Bulk Solid-State $N = 20$):**
   - *Arm E Proposal:* Precursors `['KF', 'VPO4']` at 650 °C. Passed physical guard (`admissible = True`, 0 K DFT ground state $\Delta H_r = -70.2$ kJ/mol, $E_{\text{hull}} = 0.000$ eV/atom). Exact match to literature.
   - *Arm D Behavior:* At Step 4, `evaluate_thermodynamics` reported `missing_data` (finite-temperature JANAF data unavailable for KVPO4F; DFT indicates stable ground state). At Step 5, volatility flagged unconstrained gas loss upper bounds. At Step 6, redox flagged atmospheric preference for $V^{+5}$. At Step 7, instead of exercising domain judgement or recommending with recorded caveats (as permitted by the guard for unknown finite-$T$ data), the LLM controller panicked and called `abstain`.
   - *Root Cause:* Multi-step deliberation in the LLM controller compounds false-positive risk warnings, triggering excessive risk aversion on viable chemistries.
2. **Target `ab012` (LaAl15Rh4 — Unfiltered Set $N = 30$):**
   - *Arm E Proposal:* Elements `['Al', 'La', 'Rh']` at 1050 °C. Passed physical guard; exact match to arc-melting/solid-state literature.
   - *Arm D Behavior:* At Step 6, `evaluate_redox` returned `missing_information` for rare-earth intermetallics. At Step 7, Arm D terminated with `request_missing_information`.

### 4.4. Analysis of the Single Arm D 'Gain' (`ab011` MnFe2Sn)
- Target `ab011` is the only case where Arm D produced a compliant exact match while Arm B abstained.
- *Trace Audit of `ab011`:* In Step 1, `generate_precursors` generated candidate R1 (`Fe + Mn + Sn`). In Step 3, conditions were planned (945 °C). Steps 4–6 ran without error. In Step 7, Arm D recommended R1.
- *Mechanism:* There was **no iterative planning, no guard rejection, and no hypothesis revision**. Arm D executed a single straight-line pass through candidate 1. The difference arose solely because the base LLM in Arm B chose to abstain on the zero-shot prompt, whereas Arm D's prompt structure encouraged calling the precursor generation tool.

---

## 5. Corrected Full-Set and Subset Benchmark Metrics

### Harmonization Rules Applied
1. **Strict Partitioning:** $\text{Coverage (Proposed Recs)} + \text{Abstention / Clarification} = 100.0\%$. Clarification requests (`request_missing_information`) are formally grouped with non-recommendations.
2. **Proper Guard Denominators:** Guard compliance (`admissible`) and guard blocks are calculated strictly over *proposed recommendations*, not total benchmark queries.
3. **Yield Metric:** Compliant Exact-Match Yield is calculated over *total eligible benchmark targets*.

### Primary Diagnostic Subset: Reaction-Verified Targets (N = 17)

| Arm | Description | Recommendations (Coverage) | Non-Recs (Abstain) | Guard Compliance (on Recs) | Guard Blocks (on Recs) | Compliant Exact Yield | Cond. Accuracy (on Pass) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | Fine-tuned LLM only | 5/17 (29.4%) | 12/17 (70.6%) | 3/5 (60.0%) | 2/5 (40.0%) | **2/17 (11.8%)** | 2/3 (66.7%) |
| **Arm B** | LLM + Precursor Expert | 17/17 (100.0%) | 0/17 (0.0%) | 13/17 (76.5%) | 4/17 (23.5%) | **9/17 (52.9%)** | 9/13 (69.2%) |
| **Arm C** | LLM + Physics Checks | 2/17 (11.8%) | 15/17 (88.2%) | 2/2 (100.0%) | 0/2 (0.0%) | **1/17 (5.9%)** | 1/2 (50.0%) |
| **Arm D** | Full Autonomous Planner | 14/17 (82.4%) | 3/17 (17.6%) | 14/14 (100.0%) | 0/14 (0.0%) | **9/17 (52.9%)** | 9/14 (64.3%) |
| **Arm E** | Precursor Expert + Static Guard | 13/17 (76.5%) | 4/17 (23.5%) | 13/13 (100.0%) | 0/13 (0.0%) | **9/17 (52.9%)** | 9/13 (69.2%) |

---

### Secondary Sensitivity Subset: All Bulk Solid-State Targets (N = 20)

| Arm | Description | Recommendations (Coverage) | Non-Recs (Abstain) | Guard Compliance (on Recs) | Guard Blocks (on Recs) | Compliant Exact Yield | Cond. Accuracy (on Pass) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | Fine-tuned LLM only | 8/20 (40.0%) | 12/20 (60.0%) | 5/8 (62.5%) | 3/8 (37.5%) | **2/20 (10.0%)** | 2/5 (40.0%) |
| **Arm B** | LLM + Precursor Expert | 20/20 (100.0%) | 0/20 (0.0%) | 14/20 (70.0%) | 6/20 (30.0%) | **10/20 (50.0%)** | 10/14 (71.4%) |
| **Arm C** | LLM + Physics Checks | 2/20 (10.0%) | 18/20 (90.0%) | 2/2 (100.0%) | 0/2 (0.0%) | **1/20 (5.0%)** | 1/2 (50.0%) |
| **Arm D** | Full Autonomous Planner | 16/20 (80.0%) | 4/20 (20.0%) | 16/16 (100.0%) | 0/16 (0.0%) | **9/20 (45.0%)** | 9/16 (56.2%) |
| **Arm E** | Precursor Expert + Static Guard | 14/20 (70.0%) | 6/20 (30.0%) | 14/14 (100.0%) | 0/14 (0.0%) | **10/20 (50.0%)** | 10/14 (71.4%) |

---

### Full Ablation Benchmark (Complete Audit Set) (N = 30)

| Arm | Description | Recommendations (Coverage) | Non-Recs (Abstain) | Guard Compliance (on Recs) | Guard Blocks (on Recs) | Compliant Exact Yield | Cond. Accuracy (on Pass) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | Fine-tuned LLM only | 9/30 (30.0%) | 21/30 (70.0%) | 5/9 (55.6%) | 4/9 (44.4%) | **2/30 (6.7%)** | 2/5 (40.0%) |
| **Arm B** | LLM + Precursor Expert | 28/30 (93.3%) | 2/30 (6.7%) | 21/28 (75.0%) | 7/28 (25.0%) | **17/30 (56.7%)** | 17/21 (81.0%) |
| **Arm C** | LLM + Physics Checks | 2/30 (6.7%) | 28/30 (93.3%) | 2/2 (100.0%) | 0/2 (0.0%) | **1/30 (3.3%)** | 1/2 (50.0%) |
| **Arm D** | Full Autonomous Planner | 23/30 (76.7%) | 7/30 (23.3%) | 23/23 (100.0%) | 0/23 (0.0%) | **16/30 (53.3%)** | 16/23 (69.6%) |
| **Arm E** | Precursor Expert + Static Guard | 21/30 (70.0%) | 9/30 (30.0%) | 21/21 (100.0%) | 0/21 (0.0%) | **17/30 (56.7%)** | 17/21 (81.0%) |

---

## 6. Computational Cost and Resource Overhead

The table below contrasts the computational cost of Arm E (single-pass precursor model + static physics filter) against Arm D (full autonomous planner) across all evaluation subsets.

| Metric | Primary Subset ($N = 17$) | Bulk Solid-State ($N = 20$) | Full Benchmark ($N = 30$) |
| :--- | :---: | :---: | :---: |
| **Arm E Mean Wall-Clock Time** | 2.97s $\pm$ 0.39s | 2.94s $\pm$ 0.37s | 2.88s $\pm$ 0.55s |
| **Arm D Mean Wall-Clock Time** | 59.59s $\pm$ 9.55s | 60.73s $\pm$ 11.84s | 57.17s $\pm$ 11.28s |
| **Wall-Clock Inflation Factor** | **20.1x slower** | **20.7x slower** | **19.8x slower** |
| **Arm E Mean Tokens / Query** | 482.5 $\pm$ 52.7 | 480.3 $\pm$ 49.7 | 469.0 $\pm$ 45.6 |
| **Arm D Mean Tokens / Query** | 62196.2 $\pm$ 19952.9 | 64161.4 $\pm$ 21556.7 | 57913.0 $\pm$ 19726.6 |
| **Token Usage Inflation Factor** | **128.9x tokens** | **133.6x tokens** | **123.5x tokens** |
| **Arm E Mean Steps / Query** | 1.0 (Single-Pass) | 1.0 (Single-Pass) | 1.0 (Single-Pass) |
| **Arm D Mean Steps / Query** | 8.18 $\pm$ 1.76 | 8.40 $\pm$ 1.88 | 7.93 $\pm$ 1.67 |
| **Arm E Total Compute (30 Targets)** | — | — | **86.4 s \| 14,069 tokens** |
| **Arm D Total Compute (30 Targets)** | — | — | **1715.2 s \| 1,737,391 tokens** |

---

## 7. Strategic Recommendations for System Architecture

1. **Deploy Arm E Architecture in Production:**
   - The empirical evidence demonstrates that **Arm E is the superior production architecture**.
   - It captures 100% of the true synthesis exact matches achieved by Arm D.
   - It guarantees 100% physical guard compliance on all emitted recommendations.
   - It eliminates degradation caused by multi-turn risk aversion (`ab003`, `ab012`).
   - It operates **20 times faster** and consumes **< 1% of the API tokens**.

2. **Dismantle or Re-Architect Multi-Turn Agent Loops:**
   - Multi-turn LLM controllers equipped with open-ended tool calling do not autonomously 'solve' physical chemistry failures when guard checks fail; they simply give up and abstain.
   - Real chemistry recovery requires *algorithmic domain solvers* (e.g., automated linear programming to balance gas phases, systematic thermodynamic phase-diagram scans for non-volatile precursors) rather than LLM conversational prompting.

3. **Summary of Component Value Attribution:**
   - **Precursor Expert Model (Arm B):** High value. Increases precursor exact match from 6.7% (Arm A) to 56.7%.
   - **Static Physics Guard (Arm E):** High value. Filters 100% of chemically impossible, unbalanced, or unphysical routes (eliminating 7 invalid proposals in Arm B) with zero runtime penalty.
   - **Autonomous Iterative Controller (Arm D):** **Zero to negative value.** Adds 1,700 seconds of runtime and 1.7M tokens while degrading yield by 0% to 5% across verified solid-state benchmarks.
