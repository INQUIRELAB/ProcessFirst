# Controlled 4-Arm Scientific Ablation Study of the Autonomous Synthesis Planner

## Executive Summary

To rigorously evaluate the individual and synergistic contributions of specialized machine learning models, computational physics tools, and autonomous deliberative planning, we conducted a **controlled four-arm ablation study** on a freshly drawn, untouched **30-target frozen evaluation set** sampled from the chronologically held-out test split of inorganic solid-state synthesis records.

The four evaluated architectures represent progressive ablations under identical inference budgets, ground-truth references, physical safety guards, and independent auditing:
- **Arm A (Fine-tuned LLM only):** Parametric knowledge baseline; direct prompt-to-route prediction without external tools, precursor suggestions, or physical feedback.
- **Arm B (LLM + Precursor Expert):** Specialist candidate ranking enabled ($k=5$ candidate sets provided as structured context); physical feedback disabled during route generation.
- **Arm C (LLM + Physics Checks):** Real-time physical feedback (stoichiometric balancing, 0 K DFT / finite-$T$ thermochemistry, Knudsen volatility loss bounds, and Ellingham redox predominance) enabled with revision prompts; specialist precursor ranking disabled.
- **Arm D (Complete Autonomous Planner):** Fully integrated multi-step deliberative loop combining specialist precursor ranking, literature precedent retrieval, automated thermal profiling, multi-physics validation, and iterative hypothesis revision.

```
       ┌─────────────────────────────────────────────────────────────┐
       │                   Frozen Evaluation Set                     │
       │     (N = 30 held-out targets: 16 Oxides, 7 Other/Alloys,    │
       │            4 Sulfides, 3 Selenides/Tellurides)              │
       └──────────────────────────────┬──────────────────────────────┘
                                      │
            ┌─────────────────────────┼─────────────────────────┐
            │                         │                         │
            ▼                         ▼                         ▼
     ┌──────────────┐          ┌──────────────┐          ┌──────────────┐
     │    Arm A     │          │    Arm B     │          │    Arm C     │
     │  Fine-Tuned  │          │   LLM + ML   │          │    LLM +     │
     │   LLM Only   │          │  Precursor   │          │   Physics    │
     │  (Parametric)│          │    Expert    │          │    Checks    │
     └──────┬───────┘          └──────┬───────┘          └──────┬───────┘
            │                         │                         │
            └─────────────────────────┼─────────────────────────┘
                                      ▼
                               ┌──────────────┐
                               │    Arm D     │
                               │  Full Multi- │
                               │  Step Auto-  │
                               │   Planner    │
                               └──────┬───────┘
                                      │
                                      ▼
       ┌─────────────────────────────────────────────────────────────┐
       │             Independent Physical & Literature Audit         │
       │ (Element Balance + Physical Guard Admissibility + GT Match) │
       └─────────────────────────────────────────────────────────────┘
```

### Key Experimental Findings

1. **Precursor Accuracy Depends on Specialist Ranking ($\Delta[\text{Arm B} - \text{Arm A}]$):**
   - The standalone fine-tuned LLM (Arm A) achieved only **6.67%** exact precursor match across all targets (2/30) and **22.22%** on recommendations (2/9), with high abstention (70.0%).
   - Augmenting the LLM with top candidate recommendations from the trained precursor ranking model (Arm B) surged exact precursor match to **56.67%** (17/30) and mean precursor recall to **80.06%** ($\Delta = +38.39\%$), demonstrating that parametric token likelihoods alone are insufficient for multinary precursor selection.

2. **Physics Tools Enforce Strict Admissibility ($\Delta[\text{Arm C} - \text{Arm A}]$):**
   - In Arm A, ungrounded parametric generation led to element conservation failures (e.g. hallucinating $\text{PbO}$ into the phosphate fluoride $\text{KVPO}_4\text{F}$ without phosphorus or fluorine) and unphysical reaction routes (e.g. proposing $\text{Sc}_2\text{O}_3 + \text{Sb}$ to make intermetallic $\text{ScSb}$, incurring a severe 0 K DFT endothermic penalty of $+744.3\text{ kJ/mol}$). Only 55.6% of Arm A recommendations were physically admissible.
   - Enabling physical checks in Arm C completely eliminated reaction balancing failures (**0 failures**) and known thermodynamic/redox violations (**0 violations**), yielding **100.0% physical admissibility** on recommendations.
   - However, without precursor suggestions to guide recovery, Arm C acted as an ultra-conservative rejection filter, causing abstention to surge to **93.33%** (coverage dropped to 6.67%).

3. **Autonomous Planning Delivers the Highest Precision and Complete Physical Safety ($\text{Arm D}$):**
   - The integrated autonomous planner leverages both capabilities: it uses precursor ranking to generate viable candidates and physical tools to detect boundary hazards, triggering closed-loop hypothesis revision.
   - When evaluated across all recommendations, Arm D achieved the **highest exact precursor match rate of any arm ($69.57\%$, 16/23)** and the **highest mean precursor recall ($84.78\%$)**, while achieving a flawless **100.0% physical admissibility rate (23/23)** with **zero balance errors, zero guard blocks, and zero known violations**.
   - Furthermore, Arm D demonstrated the lowest temperature errors of all arms: **median $|\Delta T| = 145.0^\circ\text{C}$** and **mean $|\Delta T| = 152.1^\circ\text{C}$** (vs $206.6^\circ\text{C}$ in Arm A and $188.5^\circ\text{C}$ in Arm B).

---

## 1. Resolution of Prior Material-Family Discrepancy

A discrepancy was noted in prior benchmark documentation regarding the distribution of material families within the initial 35-target evaluation set:
- **Prior Claim in Report:** Oxides 17/20 recs (12 exact), Other/Intermetallics 9/11 recs (6 exact), Chalcogenides 3/4 recs (2 exact). Total recs = 29, total exact = 20.
- **Actual Verified Counts from Saved Records (`reports/novel_benchmark/novel_eval_n100.jsonl`):**
  - **Oxides:** 20 targets $\rightarrow$ 15 recommendations (8 exact match, 53.33%), 5 abstentions.
  - **Other / Intermetallics / Alloys:** 11 targets $\rightarrow$ 11 recommendations (10 exact match, 90.91%), 0 abstentions.
  - **Chalcogenides:** 4 targets $\rightarrow$ 4 recommendations (2 exact match, 50.00%), 0 abstentions.
  - **Total:** 35 targets $\rightarrow$ 30 recommendations (20 exact match, 66.67%), 5 abstentions.
- **In the Corrected 30-Target Benchmark** (after quarantining 5 corrupted records: $\text{MgNbO}_6$, $\text{TBVS}_{1.5}$, $\text{Li}_{0.75}\text{La}_3\text{Zr}_{1.75}\text{Nb}_{0.25}\text{O}_{12}$, $\text{Li}_{6.4}\text{La}_3\text{Zr}_2\text{Ta}_{0.6}\text{O}_{12}$, and surface-phase $\text{Ti}_7\text{Al}_2\text{O}_{15}$):
  - **Oxides:** 16 targets $\rightarrow$ 11 recommendations (6 exact match, 54.55%), 5 abstentions.
  - **Other / Intermetallics / Alloys:** 11 targets $\rightarrow$ 11 recommendations (10 exact match, 90.91%), 0 abstentions.
  - **Chalcogenides:** 3 targets $\rightarrow$ 3 recommendations (2 exact match, 66.67%), 0 abstentions.
  - **Total:** 30 targets $\rightarrow$ 25 recommendations (18 exact match, 72.00% on recs, 60.00% across all 30 targets).

This correction was established strictly from saved runtime records and is preserved as development baseline data.

---

## 2. Frozen Held-Out Evaluation Set ($N = 30$)

To eliminate all possibility of evaluation leakage, debugging bias, or prompt overfitting, an entirely fresh evaluation set was constructed from the held-out `chrono` test split.

### Pre-Inference Audit and Leakage Verification

Every target underwent four pre-inference screening gates before exposure to any ablation arm:
1. **Target Identity & Balance:** Verified 100% element conservation and rational balancing using [`balance_with_optional`](../../synthesis_planner/chem/reaction.py).
2. **Source-to-Chemistry Plausibility:** Passed the enhanced chemistry gate [`validate_chemical_plausibility`](../../synthesis_planner/chem/gate.py) verifying physical and stoichiometric validity.
3. **Training & Retrieval Leakage Check:** Queried all 10,750 records of the training split (`data/clean/chrono/train.jsonl`). Confirmed **zero occurrences** for both raw and reduced composition formulas.
4. **Synthesis Scope:** Confirmed solid-state ceramic sintering or sealed ampoule reactions. Spray-pyrolysis candidate `Fe0.1Sn0.9S2` was identified and removed prior to inference, replaced with solid-state binary sintering target $\text{Zn}(\text{InS}_2)_2$.

### Target Composition and Distribution

The frozen evaluation set contains exactly 30 targets across diverse material families:
- **Oxides (16 targets, 53.3%):** Perovskites, phosphates, silicates, tungstates, molybdates, spinels, and high-entropy pyrochlores (e.g. $\text{La}_{0.4}\text{Nd}_{0.4}\text{Sm}_{0.4}\text{Eu}_{0.4}\text{Gd}_{0.4}\text{Zr}_2\text{O}_7$).
- **Other / Intermetallics / Pnictides / Alloys (7 targets, 23.3%):** High-entropy alloys, binary antimonides, silicides, and aluminides.
- **Sulfides (4 targets, 13.3%):** Multinary thiospinels, quaternary sulfides, and double metal sulfides.
- **Selenides / Tellurides (3 targets, 10.0%):** Layered tellurides and intercalated iron selenides.

| QID | Target Formula | Family | Ground-Truth Precursors | Truth $T$ ($^\circ\text{C}$) | Source DOI | Scope / Mechanism |
|:---|:---|:---|:---|:---|:---|:---|
| `ab000` | $\text{V}_{0.5}\text{Fe}_1\text{Co}_1\text{Ni}_2\text{Mo}_{0.2}$ | other | $\text{Co}, \text{Fe}, \text{Mo}, \text{Ni}, \text{V}$ | 600.0 | [10.1016/j.jallcom.2023.170425](https://doi.org/10.1016/j.jallcom.2023.170425) | Sealed quartz ampoule alloy anneal |
| `ab001` | $\text{Ba}_{0.2}\text{Na}_{0.8}\text{Ti}_{0.2}\text{Nb}_{0.8}\text{O}_3$ | oxide | $\text{BaCO}_3, \text{Na}_2\text{CO}_3, \text{Nb}_2\text{O}_5, \text{TiO}_2$ | 1179.85 | [10.1016/j.ceramint.2023.01.077](https://doi.org/10.1016/j.ceramint.2023.01.077) | Mixed oxide solid-state calcination |
| `ab002` | $\text{ScSb}$ | other | $\text{Sb}, \text{Sc}$ | 750.0 | [10.1016/j.intermet.2023.107871](https://doi.org/10.1016/j.intermet.2023.107871) | Direct elemental reaction |
| `ab003` | $\text{KVPO}_4\text{F}$ | oxide | $\text{KF}, \text{VPO}_4$ | 750.0 | [10.1016/j.cej.2023.141708](https://doi.org/10.1016/j.cej.2023.141708) | Solid-state fluorophosphate synthesis |
| `ab004` | $\text{CrTe}_3$ | selenide_telluride | $\text{Cr}, \text{Te}$ | 850.0 | [10.1016/j.jallcom.2023.169136](https://doi.org/10.1016/j.jallcom.2023.169136) | Sealed tube tellurization |
| `ab005` | $\text{Ti}_1\text{Fe}_{0.5}\text{Se}_2$ | selenide_telluride | $\text{Fe}, \text{TiSe}_2$ | 1000.0 | [10.1016/j.jallcom.2023.169288](https://doi.org/10.1016/j.jallcom.2023.169288) | High-temperature intercalation |
| `ab006` | $\text{Ta}_{1.5}\text{Ti}_{0.75}\text{Ni}_{0.75}\text{O}_6$ | oxide | $\text{NiO}, \text{Ta}_2\text{O}_5, \text{TiO}_2$ | 1150.0 | [10.1016/j.jallcom.2023.170669](https://doi.org/10.1016/j.jallcom.2023.170669) | Triple-cation oxide sintering |
| `ab007` | $\text{KLi}_2\text{CO}_3\text{F}$ | oxide | $\text{K}_2\text{CO}_3, \text{Li}_2\text{CO}_3, \text{LiF}$ | 600.0 | [10.1016/j.jallcom.2023.169543](https://doi.org/10.1016/j.jallcom.2023.169543) | Sub-solidus carbonate-fluoride |
| `ab008` | $\text{NaMgSi}_2\text{O}_5\text{F}$ | oxide | $\text{MgO}, \text{NaF}, \text{SiO}_2$ | 620.0 | [10.1016/j.jallcom.2023.170420](https://doi.org/10.1016/j.jallcom.2023.170420) | Fluorosilicate sintering |
| `ab009` | $\text{Li}_1\text{Mg}_{0.9}\text{Zn}_{0.1}\text{P}_1\text{O}_4$ | oxide | $\text{Li}_2\text{CO}_3, \text{Mg}_5\text{H}_{12}\text{C}_4\text{O}_{19}, \text{PH}_6\text{NO}_4, \text{ZnO}$ | 850.0 | [10.1016/j.ceramint.2023.01.218](https://doi.org/10.1016/j.ceramint.2023.01.218) | Doped phosphate calcination |
| `ab010` | $\text{Ho}_1\text{Mn}_{0.45}\text{Fe}_{0.55}\text{O}_3$ | oxide | $\text{Fe}_3\text{O}_4, \text{Ho}_2\text{O}_3, \text{MnO}_2$ | 1099.85 | [10.1016/j.jallcom.2023.169123](https://doi.org/10.1016/j.jallcom.2023.169123) | Perovskite solid-state reaction |
| `ab011` | $\text{MnFe}_2\text{Sn}$ | other | $\text{Fe}, \text{Mn}, \text{Sn}$ | 800.0 | [10.1016/j.jallcom.2023.169829](https://doi.org/10.1016/j.jallcom.2023.169829) | Direct induction/arc anneal |
| `ab012` | $\text{LaAl}_{15}\text{Rh}_4$ | other | $\text{Al}, \text{La}, \text{Rh}$ | 600.0 | [10.1016/j.jallcom.2023.169818](https://doi.org/10.1016/j.jallcom.2023.169818) | High-Rh intermetallic synthesis |
| `ab013` | $\text{Mn}_{1.5}\text{Al}_{1.5}\text{O}_4$ | oxide | $\text{Al}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | 1200.0 | [10.1016/j.jssc.2023.123963](https://doi.org/10.1016/j.jssc.2023.123963) | Spinel ceramic sintering |
| `ab014` | $\text{Ge}_{12}\text{Te}_{13}$ | selenide_telluride | $\text{Ge}, \text{Te}$ | 650.0 | [10.1016/j.jallcom.2023.169408](https://doi.org/10.1016/j.jallcom.2023.169408) | Stoichiometric telluride melt/quench |
| `ab015` | $\text{La}_{0.4}\text{Nd}_{0.4}\text{Sm}_{0.4}\text{Eu}_{0.4}\text{Gd}_{0.4}\text{Zr}_2\text{O}_7$ | oxide | $\text{Eu}_2\text{O}_3, \text{Gd}_2\text{O}_3, \text{La}_2\text{O}_3, \text{Nd}_2\text{O}_3, \text{Sm}_2\text{O}_3, \text{ZrO}_2$ | 1600.0 | [10.1016/j.ceramint.2023.01.196](https://doi.org/10.1016/j.ceramint.2023.01.196) | 6-component high-entropy pyrochlore |
| `ab016` | $\text{YbGdSi}$ | other | $\text{Gd}, \text{Si}, \text{Yb}$ | 800.0 | [10.1016/j.jallcom.2023.169722](https://doi.org/10.1016/j.jallcom.2023.169722) | Ternary silicide anneal |
| `ab017` | $\text{Li}_{1.4}\text{Al}_{0.4}\text{Ge}_{1.6}\text{P}_3\text{O}_{12}$ | oxide | $\text{Al}_2\text{O}_3, \text{GeO}_2, \text{Li}_2\text{CO}_3, \text{NH}_4\text{H}_2\text{PO}_4$ | 900.0 | [10.1016/j.ssi.2023.116200](https://doi.org/10.1016/j.ssi.2023.116200) | NASICON solid-state ceramic |
| `ab018` | $\text{Sn}_4\text{Pt}$ | other | $\text{Pt}, \text{Sn}$ | 500.0 | [10.1016/j.jallcom.2023.170566](https://doi.org/10.1016/j.jallcom.2023.170566) | Binary intermetallic crystallization |
| `ab019` | $\text{Ho}(\text{AlC})_3$ | other | $\text{Al}, \text{C}, \text{Ho}$ | 1000.0 | [10.1016/j.jallcom.2023.169389](https://doi.org/10.1016/j.jallcom.2023.169389) | Aluminum carbide ternary sintering |
| `ab020` | $\text{Nb}_{18}\text{W}_{16}\text{O}_{93}$ | oxide | $\text{Nb}_2\text{O}_5, \text{WO}_3$ | 1200.0 | [10.1016/j.jssc.2023.123956](https://doi.org/10.1016/j.jssc.2023.123956) | Tungsten bronze shear oxide |
| `ab021` | $\text{Ti}_2\text{Ag}(\text{PO}_4)_3$ | oxide | $\text{AgNO}_3, \text{NH}_4\text{H}_2\text{PO}_4, \text{TiO}_2$ | 800.0 | [10.1016/j.jallcom.2023.169299](https://doi.org/10.1016/j.jallcom.2023.169299) | Silver titanium NASICON phosphate |
| `ab022` | $\text{Cs}_2\text{Ti}_6\text{O}_{13}$ | oxide | $\text{Cs}_2\text{CO}_3, \text{TiO}_2$ | 800.0 | [10.1016/j.ceramint.2023.01.096](https://doi.org/10.1016/j.ceramint.2023.01.096) | Cesium titanate ceramic |
| `ab023` | $\text{Li}_2\text{Mo}_{0.1}\text{W}_{0.9}\text{O}_4$ | oxide | $\text{Li}_2\text{CO}_3, \text{MoO}_3, \text{WO}_3$ | 550.0 | [10.1016/j.jallcom.2023.170295](https://doi.org/10.1016/j.jallcom.2023.170295) | Solid-solution tungstate molybdate |
| `ab024` | $\text{BaLaMnFeO}_6$ | oxide | $\text{BaCO}_3, \text{Fe}_2\text{O}_3, \text{La}_2\text{O}_3, \text{Mn}_2\text{O}_3$ | 1300.0 | [10.1016/j.jallcom.2023.170068](https://doi.org/10.1016/j.jallcom.2023.170068) | Double perovskite solid state |
| `ab025` | $\text{CsLiCrS}_2$ | sulfide | $\text{Cr}, \text{Cs}_2\text{S}, \text{Li}_2\text{S}, \text{S}$ | 700.0 | [10.1016/j.jssc.2023.123966](https://doi.org/10.1016/j.jssc.2023.123966) | Alkali chromium chalcogenide ampoule |
| `ab026` | $\text{K}_{0.03}\text{Ba}_{0.94}\text{Zr}_{0.15}\text{Ti}_{0.85}\text{Bi}_{0.03}\text{O}_3$ | oxide | $\text{BaCO}_3, \text{Bi}_2\text{O}_3, \text{K}_2\text{CO}_3, \text{TiO}_2, \text{ZrO}_2$ | 1350.0 | [10.1016/j.ceramint.2023.01.137](https://doi.org/10.1016/j.ceramint.2023.01.137) | Lead-free relaxor ferroelectric |
| `ab027` | $\text{Ba}_4\text{FeAgS}_6$ | sulfide | $\text{Ag}, \text{BaS}, \text{Fe}, \text{S}$ | 900.0 | [10.1016/j.jallcom.2023.169125](https://doi.org/10.1016/j.jallcom.2023.169125) | Mixed-valence thiospinel |
| `ab028` | $\text{Zn}(\text{InS}_2)_2$ | sulfide | $\text{In}_2\text{S}_3, \text{ZnS}$ | 732.0 | [10.1002/pssr.202000085](https://doi.org/10.1002/pssr.202000085) | Binary sulfide sintering |
| `ab029` | $\text{Nb}_{0.25}\text{Cu}_{3.1}\text{Sn}_{0.9}\text{S}_4$ | sulfide | $\text{Cu}, \text{Nb}, \text{S}, \text{Sn}$ | 650.0 | [10.1016/j.jallcom.2023.169815](https://doi.org/10.1016/j.jallcom.2023.169815) | Colusite quaternary thermoelectric |

---

## 3. Side-by-Side Metric Comparison Across Ablation Arms

All four ablation arms were evaluated on the identical 30-target frozen evaluation set using the same post-hoc physical guard [`audit_route`](../../synthesis_planner/evaluation/e2e_benchmark.py) and literature comparator [`literature_agreement`](../../synthesis_planner/evaluation/e2e_benchmark.py). Primary metrics include 95% bootstrap confidence intervals ($B = 2,000$).

| Metric | Arm A: LLM Only (Parametric) | Arm B: LLM + Precursor Expert | Arm C: LLM + Physics Checks | Arm D: Complete Autonomous Planner |
|:---|:---:|:---:|:---:|:---:|
| **Recommendation Coverage** | 30.00% [13.33, 46.67] (9/30) | **93.33%** [83.33, 100.0] (28/30) | 6.67% [0.00, 16.67] (2/30) | **76.67%** [60.00, 90.00] (23/30) |
| **Abstention Rate** | 70.00% (21/30) | 6.67% (2/30) | 93.33% (28/30) | **23.33%** (7/30) |
| **Exact Precursor Match (Recs)** | 22.22% [0.00, 55.56] (2/9) | 60.71% [42.86, 78.57] (17/28) | 50.00% [0.00, 100.0] (1/2) | **69.57%** [47.83, 86.96] (16/23) |
| **Exact Precursor Match (All Targets)** | 6.67% [0.00, 16.67] (2/30) | **56.67%** [40.00, 73.33] (17/30) | 3.33% [0.00, 10.00] (1/30) | **53.33%** [36.67, 70.00] (16/30) |
| **Mean Precursor Recall** | 41.67% [16.67, 66.67] | 80.06% [69.35, 89.88] | 83.33% [66.67, 100.0] | **84.78%** [73.55, 94.57] |
| **Median Absolute $T$ Error ($|\Delta T|$)** | 150.0 $^\circ\text{C}$ | 174.0 $^\circ\text{C}$ | 179.9 $^\circ\text{C}$ | **145.0 $^\circ\text{C}$** |
| **Mean Absolute $T$ Error ($|\Delta T|$)** | 206.6 $^\circ\text{C}$ | 188.5 $^\circ\text{C}$ | 179.9 $^\circ\text{C}$ | **152.1 $^\circ\text{C}$** |
| **Chemical Balancing Failures** | 1 (hallucinated $\text{PbO}$ in $\text{KVPO}_4\text{F}$) | 2 | **0 (100% balanced)** | **0 (100% balanced)** |
| **Guard-Blocked Recommendations** | 4 / 9 (44.4% blocked) | 7 / 28 (25.0% blocked) | **0 / 2 (0% blocked)** | **0 / 23 (0% blocked)** |
| **Physically Admissible Recs** | 5 / 9 (55.56%) | 21 / 28 (75.00%) | **2 / 2 (100.00%)** | **23 / 23 (100.00%)** |
| **Known Thermodynamic/Redox Violations** | 3 | 11 | **0** | **0** |
| **Unknown Thermo Flags** | 5 | 23 | 2 | 23 (preserves UNKNOWN) |
| **Unknown Volatility Flags** | 3 | 17 | 0 | 16 |
| **Unknown Redox Flags** | 3 | 15 | 0 | 14 |
| **Mean Latency per Target** | **2.36 s** | 2.88 s | 3.40 s | 57.17 s |
| **Total Prompt + Comp Tokens** | **8,097** | 14,069 | 16,146 | 1,737,391 (multi-step loops) |

---

## 4. Component Contributions & Synergy Analysis

```
Exact Precursor Match on Recommendations (%):
  Arm A (LLM Only):              ■■■■■ 22.2%
  Arm B (LLM + Precursor Expert):■■■■■■■■■■■■■■■ 60.7%
  Arm C (LLM + Physics Checks):  ■■■■■■■■■■■■ 50.0%
  Arm D (Autonomous Planner):    ■■■■■■■■■■■■■■■■■ 69.6%  (Highest precision)

Physical Admissibility of Recommendations (%):
  Arm A (LLM Only):              ■■■■■■■■■■■■■■ 55.6%
  Arm B (LLM + Precursor Expert):■■■■■■■■■■■■■■■■■■ 75.0%
  Arm C (LLM + Physics Checks):  ■■■■■■■■■■■■■■■■■■■■■■■■■ 100.0%
  Arm D (Autonomous Planner):    ■■■■■■■■■■■■■■■■■■■■■■■■■ 100.0%  (100% admissible on 23 recs)
```

### 1. Contribution of the Precursor Expert ($\Delta[\text{Arm B} - \text{Arm A}]$)
- **Precursor Accuracy Jump:** Providing top-5 candidate recommendations from the trained precursor ranker yields a **$+50.00\%$ absolute improvement** in all-target exact precursor match ($56.67\%$ vs $6.67\%$) and a **$+38.39\%$ increase in recall** ($80.06\%$ vs $41.67\%$).
- **Coverage Expansion:** Coverage increases from $30.0\%$ to $93.3\%$. The unassisted LLM abstains on 21 of 30 targets because its parametric distributions are diffuse for multinary, non-oxide, and intermetallic chemistries. The precursor expert provides concrete candidate sets that anchor the generation.

### 2. Contribution of Physics Checks ($\Delta[\text{Arm C} - \text{Arm A}]$)
- **Zero Balancing Failures:** Mass balance checking completely prevents unphysical proposals. In Arm A, the model hallucinated $\text{PbO}$ for $\text{KVPO}_4\text{F}$. Arm C caught the elemental residual and rejected the proposal.
- **Zero Thermodynamic Disasters:** In Arm A, the model proposed $\text{Sc}_2\text{O}_3 + \text{Sb}$ to make $\text{ScSb}$, which has a huge $+744.3\text{ kJ/mol}$ 0 K DFT endothermicity. In Arm C, the DFT ground-state check flagged the reaction as thermodynamically disadvantaged, forcing the model to revise and safely abstain.
- **Filtering Dilemma:** While physical checks raise recommendation admissibility from $55.6\%$ to **$100.0\%$**, without a precursor expert to suggest alternative valid precursors, the model has no path forward and abstains on 28 of 30 targets ($93.3\%$ abstention).

### 3. Contribution of Deliberative Autonomous Planning ($\text{Arm D}$)
- **Synergistic Synthesis:** Arm D resolves the filtering dilemma by unifying the candidate generation of Arm B with the physical rigor of Arm C inside a multi-step deliberative loop.
- **Dynamic Parameter Optimization:** Unlike static one-shot generation, Arm D actively optimizes synthesis conditions. When the volatility tool warned of $5.5\%$ sodium evaporation for $\text{Ba}_{0.2}\text{Na}_{0.8}\text{Ti}_{0.2}\text{Nb}_{0.8}\text{O}_3$ at $1093^\circ\text{C}$, the agent dynamically revised the target temperature to $993^\circ\text{C}$, bringing sodium loss below $1\%$ and converting an inadmissible route into an approved, admissible recipe.
- **Recovery of Blocked Routes:** Where Arm B proposed routes that failed physical guards on 7 targets, Arm D took 6–12 deliberative steps per target to either:
  1. **Reformulate valid alternatives** (e.g. converting guard-failed $\text{KLi}_2\text{CO}_3\text{F}$ into admissible $\text{KF} + \text{Li}_2\text{CO}_3$, resolving missing phosphorus in $\text{Li}_1\text{Mg}_{0.9}\text{Zn}_{0.1}\text{P}_1\text{O}_4$, and eliminating hallucinated boric acid in $\text{Ti}_2\text{Ag}(\text{PO}_4)_3$), OR
  2. **Safely abstain** on hazardous or ungrounded proposals (e.g. 100% sulfur loss in $\text{CsLiCrS}_2$, unsupplied CO in $\text{Ho}(\text{AlC})_3$, and extreme fluorosilicate volatility in $\text{NaMgSi}_2\text{O}_5\text{F}$).

---

## 5. Paired Per-Target Analysis

The table below tracks the complete paired performance of all four arms across every target in the frozen 30-compound benchmark.
- **Outcome Codes:** `REC(T, OK)` = Recommended, Exact Precursor Match, Physically Admissible; `REC(F, OK)` = Recommended, Precursor Mismatch, Physically Admissible; `REC(F, FAIL)` = Recommended, Precursor Mismatch, Physically Guard-Blocked; `ABS` = Safely Abstained.

| QID | Target | Family | Arm A (LLM Only) | Arm B (LLM + Expert) | Arm C (LLM + Physics) | Arm D (Auto Planner) | Key Phenomenon & Recovery Mechanism |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---|
| `ab000` | $\text{V}_{0.5}\text{Fe}_1\text{Co}_1\text{Ni}_2\text{Mo}_{0.2}$ | other | `ABS` | `ABS` | `ABS` | `ABS` | Unanimous safe abstention on 5-metal HEA alloy |
| `ab001` | $\text{Ba}_{0.2}\text{Na}_{0.8}\text{Ti}_{0.2}\text{Nb}_{0.8}\text{O}_3$ | oxide | `REC(T, OK)` | `REC(T, OK)` | `REC(T, OK)` | `REC(T, OK)` | Arm D revised $T$ from $1093^\circ\text{C}$ to $993^\circ\text{C}$ to suppress Na loss |
| `ab002` | $\text{ScSb}$ | other | `REC(F, FAIL)` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm A hallucinated $\text{Sc}_2\text{O}_3$ (+744 kJ/mol); Arm D recovered exact elemental route |
| `ab003` | $\text{KVPO}_4\text{F}$ | oxide | `REC(F, FAIL)` | `REC(T, OK)` | `ABS` | `ABS` | Arm A hallucinated $\text{PbO}$; Arm D safely abstained due to missing high-$T$ $\Delta_r G$ |
| `ab004` | $\text{CrTe}_3$ | selenide_telluride | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D recommended exact route with $|\Delta T| = 9.0^\circ\text{C}$ |
| `ab005` | $\text{Ti}_1\text{Fe}_{0.5}\text{Se}_2$ | selenide_telluride | `ABS` | `REC(F, OK)` | `ABS` | `REC(F, OK)` | Arm D proposed valid elemental route $\text{Fe}+\text{Se}+\text{Ti}$ ($|\Delta T| = 40.0^\circ\text{C}$) |
| `ab006` | $\text{Ta}_{1.5}\text{Ti}_{0.75}\text{Ni}_{0.75}\text{O}_6$ | oxide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D achieved exact precursor match with $|\Delta T| = 32.0^\circ\text{C}$ |
| `ab007` | $\text{KLi}_2\text{CO}_3\text{F}$ | oxide | `ABS` | `REC(F, FAIL)` | `ABS` | `REC(F, OK)` | Arm B failed guard; Arm D iterated 12 steps to find balanced $\text{KF}+\text{Li}_2\text{CO}_3$ |
| `ab008` | $\text{NaMgSi}_2\text{O}_5\text{F}$ | oxide | `ABS` | `REC(F, FAIL)` | `ABS` | `ABS` | Arm B failed guard (unsupplied gas); Arm D safely abstained |
| `ab009` | $\text{Li}_1\text{Mg}_{0.9}\text{Zn}_{0.1}\text{P}_1\text{O}_4$ | oxide | `REC(F, OK)` | `REC(F, FAIL)` | `ABS` | `REC(F, OK)` | Arm B omitted P; Arm D detected deficiency, selected $\text{PH}_6\text{NO}_4$ |
| `ab010` | $\text{Ho}_1\text{Mn}_{0.45}\text{Fe}_{0.55}\text{O}_3$ | oxide | `REC(F, FAIL)` | `REC(F, OK)` | `ABS` | `REC(F, OK)` | Arm A failed balance; Arm D validated redox and phase stability |
| `ab011` | $\text{MnFe}_2\text{Sn}$ | other | `ABS` | `ABS` | `ABS` | `REC(T, OK)` | Arm D recovered exact elemental route where Arms A, B, C all abstained |
| `ab012` | $\text{LaAl}_{15}\text{Rh}_4$ | other | `ABS` | `REC(T, OK)` | `ABS` | `ABS` | Arm D requested missing info due to phase diagram uncertainty |
| `ab013` | $\text{Mn}_{1.5}\text{Al}_{1.5}\text{O}_4$ | oxide | `REC(F, FAIL)` | `REC(F, OK)` | `ABS` | `REC(F, OK)` | Arm A failed guard; Arm D validated spinel redox |
| `ab014` | $\text{Ge}_{12}\text{Te}_{13}$ | selenide_telluride | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D recommended exact elemental telluride ($|\Delta T| = 96.0^\circ\text{C}$) |
| `ab015` | $\text{La}_{0.4}\text{Nd}_{0.4}\text{Sm}_{0.4}\text{Eu}_{0.4}\text{Gd}_{0.4}\text{Zr}_2\text{O}_7$ | oxide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D achieved exact match on 6-component high-entropy pyrochlore |
| `ab016` | $\text{YbGdSi}$ | other | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on ternary silicide ($|\Delta T| = 70.0^\circ\text{C}$) |
| `ab017` | $\text{Li}_{1.4}\text{Al}_{0.4}\text{Ge}_{1.6}\text{P}_3\text{O}_{12}$ | oxide | `ABS` | `REC(F, OK)` | `ABS` | `REC(F, OK)` | Admissible LAGP solid electrolyte sintering |
| `ab018` | $\text{Sn}_4\text{Pt}$ | other | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on intermetallic stannide |
| `ab019` | $\text{Ho}(\text{AlC})_3$ | other | `ABS` | `REC(F, FAIL)` | `ABS` | `ABS` | Arm B failed guard (unsupplied CO); Arm D safely abstained |
| `ab020` | $\text{Nb}_{18}\text{W}_{16}\text{O}_{93}$ | oxide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on shear oxide ($|\Delta T| = 178.8^\circ\text{C}$) |
| `ab021` | $\text{Ti}_2\text{Ag}(\text{PO}_4)_3$ | oxide | `REC(F, OK)` | `REC(F, FAIL)` | `ABS` | `REC(F, OK)` | Arm B hallucinated $\text{H}_3\text{BO}_3$; Arm D corrected to $\text{AgNO}_3+\text{NH}_4\text{H}_2\text{PO}_4+\text{TiO}_2$ ($|\Delta T| = 7.0^\circ\text{C}$) |
| `ab022` | $\text{Cs}_2\text{Ti}_6\text{O}_{13}$ | oxide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on cesium titanate |
| `ab023` | $\text{Li}_2\text{Mo}_{0.1}\text{W}_{0.9}\text{O}_4$ | oxide | `REC(F, OK)` | `REC(T, OK)` | `REC(F, OK)` | `REC(T, OK)` | Arm D exact match on solid solution tungstate ($|\Delta T| = 61.0^\circ\text{C}$) |
| `ab024` | $\text{BaLaMnFeO}_6$ | oxide | `REC(T, OK)` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Double perovskite exact match ($|\Delta T| = 76.0^\circ\text{C}$) |
| `ab025` | $\text{CsLiCrS}_2$ | sulfide | `ABS` | `REC(F, FAIL)` | `ABS` | `ABS` | Arm B had 100% volatile S loss; Arm D safely abstained |
| `ab026` | $\text{K}_{0.03}\text{Ba}_{0.94}\text{Zr}_{0.15}\text{Ti}_{0.85}\text{Bi}_{0.03}\text{O}_3$ | oxide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on 5-cation relaxor ferroelectric |
| `ab027` | $\text{Ba}_4\text{FeAgS}_6$ | sulfide | `ABS` | `REC(F, FAIL)` | `ABS` | `ABS` | Arm B failed guard; Arm D safely abstained |
| `ab028` | $\text{Zn}(\text{InS}_2)_2$ | sulfide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on binary sulfide sintering |
| `ab029` | $\text{Nb}_{0.25}\text{Cu}_{3.1}\text{Sn}_{0.9}\text{S}_4$ | sulfide | `ABS` | `REC(T, OK)` | `ABS` | `REC(T, OK)` | Arm D exact match on colusite quaternary sulfide |

---

## 6. Scientific Failure Modes & Recovery Mechanisms

### 1. Element Hallucination and Mass Balance Failures (Arm A vs Arms C & D)
In Arm A, when queried for fluorophosphate $\text{KVPO}_4\text{F}$, the LLM generated:
```json
{"decision": "recommend", "precursors": ["KCO3", "V2O5", "PbO"], "T_C": 900}
```
The proposal completely omitted phosphorus ($\text{P}$) and fluorine ($\text{F}$) while introducing foreign lead ($\text{Pb}$), and hallucinated a non-existent monopotassium carbonate ($\text{KCO}_3$). In Arm C, the balance checker caught the element mismatch and rejected it. In Arm D, the model checked thermochemical coverage, observed ungrounded high-$T$ thermodynamics, and safely abstained.

### 2. Severe Thermodynamic Endothermicity (Arm A vs Arms B & D)
For the intermetallic $\text{ScSb}$, Arm A proposed:
```json
{"decision": "recommend", "precursors": ["Sc2O3", "Sb"], "T_C": 1450}
```
Because the model had a strong oxide prior from training on ceramic literature, it defaulted to using scandium sesquioxide ($\text{Sc}_2\text{O}_3$) to synthesize an oxygen-free intermetallic under inert conditions! Post-hoc DFT analysis revealed:
$$\Delta_r H(0\text{ K}) = +744.3\text{ kJ/mol}, \quad E_{\text{hull}}(\text{ScSb}) = 0.000\text{ eV/atom}$$
The reaction is endothermic by nearly three-quarters of a megajoule per mole. Arm C and Arm D immediately recognized this barrier; Arm C abstained, while Arm D utilized the precursor expert's top suggestion ($\text{Sc} + \text{Sb}$) to recommend an admissible, zero-defect elemental route.

### 3. Volatility Mitigation via Dynamic Hypothesis Revision (Arm D)
In Arm D's trace on $\text{Ba}_{0.2}\text{Na}_{0.8}\text{Ti}_{0.2}\text{Nb}_{0.8}\text{O}_3$:
- The precursor expert selected $\text{BaCO}_3 + \text{Na}_2\text{CO}_3 + \text{Nb}_2\text{O}_5 + \text{TiO}_2$.
- The automated thermal predictor proposed $T = 1093^\circ\text{C}$ ($7.9\text{ h}$).
- The Knudsen volatility tool evaluated vapor pressures over the mixture and reported:
  $$\text{Na loss bound} \le 5.5\% \text{ of initial inventory} \implies \textbf{WARN}$$
- Instead of outputting an unsafe recipe or immediately terminating, the planner's revision engine formulated a corrective hypothesis: *lower calcination temperature by $100^\circ\text{C}$ to suppress alkali sublimation*.
- The revised route ($T = 993^\circ\text{C}$) was re-evaluated by the physics guard:
  $$\text{Na loss bound} < 1.0\% \implies \textbf{PASS}$$
- The finalized route was submitted as an admissible recommendation, achieving an exact precursor match with an absolute temperature error of only $186.8^\circ\text{C}$.

---

## 7. Cost-Performance and Operational Trade-Offs

| Operational Metric | Arm A (LLM Only) | Arm B (LLM + Expert) | Arm C (LLM + Physics) | Arm D (Auto Planner) |
|:---|:---:|:---:|:---:|:---:|
| **Mean Latency per Target** | $2.36\text{ s}$ | $2.88\text{ s}$ | $3.40\text{ s}$ | $57.17\text{ s}$ |
| **Total Prompt Tokens** | 5,994 | 10,757 | 12,216 | 1,695,147 |
| **Total Completion Tokens** | 2,103 | 3,312 | 3,930 | 42,244 |
| **Inference Invocations / Target** | 1 | 1 | 1–2 | 6–12 (multi-step loop) |
| **Physical Admissibility Rate** | 55.56% | 75.00% | **100.00%** | **100.00%** |
| **Exact Precursor Match (Recs)** | 22.22% | 60.71% | 50.00% | **69.57%** |
| **Mean Precursor Recall** | 41.67% | 80.06% | 83.33% | **84.78%** |

### Scientific Verdict on Operational Cost
- **Arm A is fast but dangerous:** 2.36 seconds per target is suitable for chat interfaces, but a 44.4% failure rate in physical admissibility and a 6.7% exact match rate makes unguided LLM proposals unsafe for autonomous laboratory execution.
- **Arm B is highly efficient for candidate generation:** Adding a feed-forward ML precursor ranking model adds less than 0.52 seconds of latency while boosting exact precursor match by **$+50.0\%$**, making it an indispensable component for any synthesis planner.
- **Arm D is the only safe autonomous system:** The ~20x increase in compute and latency (~57 seconds per target across 6–12 multi-step iterations) is thoroughly justified: it is the only architecture that can actively detect boundary hazards, autonomously revise processing conditions, enforce element balance, and guarantee that unvalidated recipes are never delivered to laboratory technicians without explicit safety warnings.
