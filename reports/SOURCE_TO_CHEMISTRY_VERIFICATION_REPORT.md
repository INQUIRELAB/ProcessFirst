# SOURCE-TO-CHEMISTRY VERIFICATION REPORT: PROVENANCE AUDIT, CHEMISTRY-GATE HARDENING, AND BENCHMARK EVIDENCE TIERS

**Status:** Complete, Source-Audited & Physically Grounded  
**Primary Engine:** Synthesis Planner Source-to-Chemistry Validation Gate ([`synthesis_planner/chem/source_validation.py`](../synthesis_planner/chem/source_validation.py))  
**Thermodynamic Reference Databases:** Materials Project 0 K DFT Database, NIST-JANAF Thermochemical Tables, NASA CEA Database  
**Benchmark Scope:** 30 Valid Blind Novel Benchmark Targets (25 Recommendations, 5 Safe Abstentions; 5 Records Quarantined)

---

## 1. Executive Summary

This report resolves source provenance discrepancies, refines the chemical plausibility classification gate, and establishes rigorous, separated evidence fields across all benchmark routes.

### Summary of Resolved Discrepancies:
1. **Source Provenance Corrections (Part A):**
   - Corrected the erroneous association of `MgNbO6` with DOI `10.1016/j.jallcom.2021.163351` (Ga-doped Nd–Fe–B magnets). The true source is *Ceramics International* (`doi: 10.1016/j.ceramint.2021.09.177`, record `B:6096`) and *J. Alloys Compd.* (`doi: 10.1016/j.jallcom.2020.154517`, record `B:43662`).
   - Corrected the erroneous association of `V1B1H1S1.5` with DOI `10.1016/j.jallcom.2020.155412` (graphene supercapacitors). The true source is *Ceramics International* (`doi: 10.1016/j.ceramint.2020.10.194`, record `B:47654`), where the glass batch acronym `TBVS1.5` ($\text{TeO}_2$-$\text{B}_2\text{O}_3$-$\text{V}_2\text{O}_5$-$\text{Sm}_2\text{O}_3$ borotellurite glass) was misparsed into chemical element symbols.
   - For `Li6.4La3Zr2Ta0.6O12` (`doi: 10.1016/j.jechem.2022.12.047`, record `B:31727`), confirmed that the publisher text itself explicitly printed nominal $\text{Li}_{6.4}\text{La}_3\text{Zr}_2\text{Ta}_{0.6}\text{O}_{12}$. The extractor accurately extracted the publisher's printed text; the stoichiometric inconsistency originated **in the source publication itself**.

2. **Chemistry Gate Hardening (Part B):**
   - Refined [`validate_chemical_plausibility`](../synthesis_planner/chem/source_validation.py#L114-L260) to eliminate the naive heuristic that classified all compounds lacking O, S, Se, Te, F, Cl, Br, and I as metallic alloys.
   - **Nitrides:** Enforce strict $\text{N}^{3-}$ formal charge envelopes. $\text{AlN}$, $\text{TiN}$, $\text{Si}_3\text{N}_4$, and $\text{GaN}$ pass; unphysical nitrides like $\text{Al}_2\text{N}$ and $\text{MgN}$ are rejected.
   - **True Metallic / Intermetallic Alloys:** Accepted as `METALLIC_ALLOY_ACCEPTED` only when composed strictly of metallic elements ($\Delta\chi$ small, delocalized metallic bonding).
   - **Pnictides, Arsenides, Carbides, and Borides:** Structural evidence from the Materials Project is prioritized (e.g. $\text{LaAs}_2$, $\text{ZnPPt}_5$, $\text{Ti}_2\text{FeNiSb}_2$ verified as on-hull phases). For uncatalogued multinary phases where formal bonding and charge assignment cannot be determined without crystal structure data, the gate preserves **`UNKNOWN`** rather than guessing PASS or FAIL.

3. **Separation of Evidence Fields (Part C):**
   - Strictly separates **Chemical Plausibility**, **Coded Guard Compliance**, **0 K Phase Stability**, **Finite-T Reaction Thermodynamics**, and **Experimental Validation**.
   - No route is described as "fully physically verified" or "experimentally validated": 25/25 recommendations have **UNKNOWN** finite-temperature reaction thermodynamics $\Delta_r G(T)$, and **0/25** have laboratory experimental demonstration. All 25 remain computational predictions requiring human expert review.

---

## 2. Five-Record Provenance Audit and Defect Locus Table

For each quarantined record, the table below distinguishes the publisher DOI, whether the defect was an error in the source publication vs a text-extraction error, the chemical plausibility failure, and the benchmark scope / leakage status:

| # | Target Formula | Record ID | Actual Source DOI & Citation | Discredited Erroneous DOI | Error Locus | Defect Mechanism | Chemical Failure Mode | Novelty & Leakage Status | Quarantine Decision |
|---|---|---|---|---|---|---|---|---|---|
| **1** | `MgNbO6` | `B:6096`<br>(alt: `B:43662`) | `10.1016/j.ceramint.2021.09.177`<br>(*Ceram. Int.* 48 (2022) 931–940) | `10.1016/j.jallcom.2021.163351`<br>*(Nd–Fe–B magnet paper)* | **Text-Extraction Error** | Extractor misparsed columbite precursor $\text{MgNb}_2\text{O}_6$ as $\text{MgNbO}_6$ | Charge deficit of $-5.00$ e.u. (Nb would require unphysical $+10$ valence; balancer added $+1.25\ \text{O}_2$) | Columbite $\text{MgNb}_2\text{O}_6$ is widespread in training data | **Quarantine Preserved** |
| **2** | `V1B1H1S1.5` | `B:47654`<br>(alt: `B:47652`, `B:47653`) | `10.1016/j.ceramint.2020.10.194`<br>(*Ceram. Int.* 47 (2021) 6154–6168) | `10.1016/j.jallcom.2020.155412`<br>*(Graphene supercapacitors)* | **Text-Extraction Error** | Glass batch acronym `TBVS1.5` ($\text{TeO}_2$-$\text{B}_2\text{O}_3$-$\text{V}_2\text{O}_5$-$\text{Sm}_2\text{O}_3$) misparsed as chemical elements | Unphysical formula with atomic H in high-temperature sulfide matrix | Benchmark scope exclusion (melt-quenched glass, not a crystalline target) | **Quarantine Preserved** |
| **3** | `Li0.75La3Zr1.75Nb0.25O12` | `B:73464` | `10.1016/j.cej.2022.138993`<br>(*Chem. Eng. J.* 451 (2023) 138993) | *None* | **Text-Extraction Error** | OCR dropped digit `6` before decimal point from cubic garnet LLZN ($\text{Li}_{6.75}\dots\text{O}_{12}$) | Severe cation deficit of $-6.00$ e.u. (cations sum to $+18.00$ vs $-24.00$; balancer added $+1.5\ \text{O}_2$) | **Training Leakage:** Corrected $\text{Li}_{6.75}\dots\text{O}_{12}$ is in training split (`A:9255`, `B:554`, `B:21916`) | **Quarantine Preserved** |
| **4** | `Li6.4La3Zr2Ta0.6O12` | `B:31727` | `10.1016/j.jechem.2022.12.047`<br>(*J. Energy Chem.* 79 (2023) 56–63) | *None* | **Error in Source Publication** | Publisher text explicitly prints nominal formula `Li6.4La3Zr2Ta0.6O12` (un-substituted Zr2); accurately extracted | Cation charge surplus of $+2.40$ e.u. across fixed-valence ions ($+26.40$ vs $-24.00$; balancer evolved $+0.6\ \text{O}_2$) | **Training Leakage:** Corrected garnet $\text{Li}_{6.4}\text{La}_3\text{Zr}_{1.4}\text{Ta}_{0.6}\text{O}_{12}$ has 53 records, multiple in train | **Quarantine Preserved** |
| **5** | `Ti7Al2O15` | `B:65485` | `10.1016/j.apsusc.2022.154776`<br>(*Appl. Surf. Sci.* 606 (2022) 154776) | *None* | **Benchmark Scope & Physical Guard** | Clean extraction, but paper studied surface phase on $\text{LiCoO}_2$ cathode, not standalone bulk ceramic | Real phase (`mp-15397`), but proposed route from oxides in air has $+900.3\text{ kJ/mol}$ disadvantage | Novel target, but disqualified due to surface scope and unassisted reduction in air | **Quarantine / Disqualification Preserved** |

---

## 3. Chemistry Gate Architecture and Decision Rules

The chemistry gate in [`synthesis_planner/chem/source_validation.py`](../synthesis_planner/chem/source_validation.py) evaluates formulas along four distinct pathways:

```mermaid
flowchart TD
    A["Target Chemical Formula"] --> B{"All elements in METALLIC_ELEMENTS?"}
    B -->|Yes| C["METALLIC_ALLOY_ACCEPTED<br>(Exempt from ionic neutrality; PASS)"]
    B -->|No| D{"Contains Strict Electronegative Anions?<br>(O, S, Se, Te, F, Cl, Br, I, N)"}
    
    D -->|Yes| E["Strict Anion Pathway<br>(Oxides, Sulfides, Halides, Nitrides)"]
    E --> E1{"All cations fixed-valence in oxide?"}
    E1 -->|Yes, |diff| > 0.5| E2["EXTRACTION_CORRUPTION_UNPHYSICAL_CHARGE (FAIL)"]
    E1 -->|No| E3{"Cation envelope [Q_min, Q_max]<br>spans anion charge demand?"}
    E3 -->|No| E2
    E3 -->|Yes| E4["PASS<br>(Accommodates mixed valence and defects)"]
    
    D -->|No| F{"Contains Intermediate Elements?<br>(P, As, Sb, C, B, Si)"}
    F -->|Yes| G["Pnictide / Carbide / Boride Pathway"]
    G --> G1{"Indexed in Materials Project<br>with Ehull <= 0.080 eV/atom?"}
    G1 -->|Yes| G2["PASS<br>(Structurally verified phase)"]
    G1 -->|No| G3{"Binary classic stoichiometry<br>(e.g. III-V pnictide, binary carbide)?"}
    G3 -->|Yes| G4["PASS<br>(Polar covalent valence balance)"]
    G3 -->|No| G5["UNKNOWN<br>(Indeterminate mixed bonding; preserved)"]
    
    F -->|No| H["UNKNOWN<br>(Unclassified bonding; preserved)"]
```

### Pathway Rules:

1. **Metallic Alloy Pathway (`METALLIC_ALLOY_ACCEPTED`):**
   - Applies when every constituent element belongs to [`METALLIC_ELEMENTS`](../synthesis_planner/chem/source_validation.py#L32-L46) (alkali, alkaline earth, rare earth, transition metals, post-transition metals: Al, Ga, In, Tl, Sn, Pb, Bi).
   - Compounds such as $\text{Fe}_4\text{Ni}$, $\text{Li}_7\text{Sn}_3$, $\text{La}_{12}\text{Al}_5\text{CuNi}_2$, $\text{GdAl}_2\text{Pd}_5$, $\text{Nd}_3\text{Rh}_2$, and $\text{Mn}_{28}\text{Zn}_{1.5}\text{Ga}_{20.5}\text{Ni}_{50}$ pass without imposing non-physical ionic charge constraints.

2. **Strict Electronegative Pathway (Oxides, Sulfides, Halides, Nitrides):**
   - Nitrides enforce $\text{N}^{3-}$ valence demand: $\text{AlN}$, $\text{TiN}$, $\text{Si}_3\text{N}_4$, and $\text{GaN}$ pass, while unphysical nitrides like $\text{Al}_2\text{N}$ (+6 vs -3) and $\text{MgN}$ (+2 vs -3) are rejected.
   - Oxides with fixed-valence cations ($\text{Li}^+, \text{La}^{3+}, \text{Zr}^{4+}, \text{Ta}^{5+}, \text{Nb}^{5+}$) strictly enforce stoichiometric neutrality within a $0.5$ e.u. tolerance. $\text{Li}_{6.4}\text{La}_3\text{Zr}_2\text{Ta}_{0.6}\text{O}_{12}$ (+2.4 e.u. surplus) and $\text{Li}_{0.75}\text{La}_3\text{Zr}_{1.75}\text{Nb}_{0.25}\text{O}_{12}$ (-6.0 e.u. deficit) are rejected.
   - Redox-active transition metals evaluate physical valence envelopes $[Q_{\min}, Q_{\max}]$. Genuine mixed-valence compounds ($\text{Fe}_3\text{O}_4$, $\text{Co}_3\text{O}_4$, $\text{Ba}_3\text{NaIr}_2\text{O}_9$, NMC cathode $\text{Li}_{1.4}\text{Mn}_{0.61}\dots\text{O}_{2.4}$) and defect nonstoichiometries ($\text{Fe}_{0.95}\text{O}$, hexaferrite $\text{Sr}_{0.4}\dots\text{O}_{19}$) pass cleanly.

3. **Pnictide, Carbide, and Boride Pathway (Mixed-Bonding Phases):**
   - Non-oxide, non-nitride pnictides, carbides, and borides are **not** assumed to be metallic alloys.
   - Materials Project structural indexing is queried: $\text{LaAs}_2$ (`mp-1102055`), $\text{ZnPPt}_5$ (`mp-1025272`), and $\text{Ti}_2\text{FeNiSb}_2$ (`mp-1217120`) are confirmed as on-hull stable phases ($E_{\text{hull}} = 0.000\text{ eV/atom}$) and pass as `structurally_verified_phase`.
   - Binary pnictides/carbides with classic 1:1 or integer polar valences ($\text{GaAs}$, $\text{InP}$, $\text{TiC}$) pass as `polar_covalent_pnictide_pass`.
   - Uncatalogued multinary or complex borides/carbides (e.g. hypothetical $\text{Nb}_9\text{Ta}_7\text{B}_{13}\text{C}_5$) where formal bonding cannot be deduced without crystal structure data preserve **`UNKNOWN`** (`status: "UNKNOWN"`, `classification: "indeterminate_mixed_bonding"`). They are neither falsely failed as corrupted nor falsely passed as proven.

---

## 4. Separation of Evidence Fields Across the 25 Recommended Routes

To uphold rigorous scientific integrity, five distinct evidence fields are maintained for every route:

| Evidence Field | Definition & Standard | Evaluation on 25 Benchmark Recommendations |
|---|---|---|
| **1. Chemical Plausibility** | Formula represents a charge-neutral ionic lattice, a structurally confirmed pnictide/boride, or a recognized metallic alloy. | **25 / 25 PASS (100%)**<br>(19 oxides, 5 metallic alloys, 1 pnictide) |
| **2. Coded Guard Compliance** | Route satisfies all programmatic constraints: mass conservation, gas supply, volatility bounds, and thermal program limits. | **25 / 25 PASS (100%)**<br>(All element-balanced, gases supplied, losses bounded) |
| **3. 0 K DFT Phase Stability** | Thermodynamic stability on the Materials Project convex hull at 0 K ($E_{\text{hull}}$ and $\Delta_r H(0\text{ K})$). | **Tier 2A (Ground State Stable, $E_{\text{hull}} \le 0.001$ eV/atom):** 5 routes (20.0%)<br>**Tier 2B (Near-Hull Metastable, $E_{\text{hull}} \le 0.080$ eV/atom):** 1 route (4.0%, $\text{La}_2\text{TiZnO}_6$)<br>**Tier 3 (Uncatalogued Multinary Phase):** 19 routes (76.0%) |
| **4. Finite-T Reaction Thermodynamics** | Reaction spontaneity $\Delta_r G(T) \le 0$ evaluated from NIST-JANAF or NASA CEA calorimetric tables at processing $T$. | **0 / 25 PROVEN (0.0%)**<br>**25 / 25 RETAINED AS UNKNOWN (100.0%)**<br>*Multinary targets lack experimental high-temperature calorimetric entropy/enthalpy tables. Data gaps are strictly reported as UNKNOWN.* |
| **5. Experimental Validation** | Independent physical synthesis and phase confirmation in a physical laboratory. | **0 / 25 EXPERIMENTALLY VALIDATED (0.0%)**<br>*All routes are computational predictions generated by the planner. No route has been validated experimentally.* |

> [!IMPORTANT]
> A recommendation is **never** described as "fully physically verified" or "experimentally proven." The 25 routes are verified to be **computationally admissible under implemented numerical constraints**, while finite-temperature thermodynamics remains **UNKNOWN** and experimental validation remains **0%**. Every recommendation carries the mandatory notice: `PREDICTION_REQUIRES_HUMAN_REVIEW`.

---

## 5. Benchmark Metrics and Denominator Stability

Because all five quarantined records were confirmed invalid targets or leakage artifacts, the 30-target benchmark denominator and scoring remain stable:

| Benchmark Metric | Original Benchmark ($N = 35$) | Prior Corrected ($N = 33$) | Final Source-Verified ($N = 30$) |
|---|---|---|---|
| **Total Evaluated Targets** | 35 | 33 | **30** |
| **Total Recommendations** | 29 (82.86%) | 28 (84.85%) | **25 (83.33%)** |
| **Safe Abstentions** | 6 (17.14%) | 5 (15.15%) | **5 (16.67%)** |
| **Exact Precursor Match (Recommendations)** | 20 / 29 (68.97%) | 19 / 28 (67.86%) | **18 / 25 (72.00%)** |
| **Exact Precursor Match (All Targets)** | 20 / 35 (57.14%) | 19 / 33 (57.58%) | **18 / 30 (60.00%)** |
| **Mean Precursor Recall** | 84.54% | 83.99% | **85.73%** |
| **Median Temperature Error ($|\Delta T|$)** | 151.0 °C | 165.5 °C | **180.0 °C** |
| **Mean Temperature Error ($|\Delta T|$)** | 180.8 °C | 185.3 °C | **187.9 °C** |
| **Finite-T Thermodynamic Pass Rate** | *Conflated with 0 K* | *Conflated with 0 K* | **0.0% (0 / 25 proven; 25 / 25 UNKNOWN)** |
| **Experimental Laboratory Validation** | 0.0% | 0.0% | **0.0% (0 / 25 validated)** |

---

## 6. Regression Testing Verification

The updated source validation and provenance suite was verified with zero regressions:
- [`synthesis_planner/tests/test_source_validation.py`](../synthesis_planner/tests/test_source_validation.py): 10 passed tests covering:
  - `test_mgnbo6_provenance_and_defect_classification`: Verifies `B:6096` / `10.1016/j.ceramint.2021.09.177`, discredits `10.1016/j.jallcom.2021.163351`.
  - `test_v1b1h1s15_tbvs_provenance_and_acronym_classification`: Verifies `B:47654` / `10.1016/j.ceramint.2020.10.194`, discredits `10.1016/j.jallcom.2020.155412`.
  - `test_li64_error_present_in_source_publication`: Confirms publisher text error in `10.1016/j.jechem.2022.12.047`.
  - `test_li075_ocr_dropped_digit_and_training_leakage`: Confirms OCR error and training leakage.
  - `test_ti7al2o15_scope_and_guard_disqualification`: Confirms surface phase scope and guard disqualification.
  - `test_nitrides_enforce_strict_valence_balance`: Verifies $\text{AlN}$, $\text{TiN}$, $\text{Si}_3\text{N}_4$ pass while $\text{Al}_2\text{N}$ and $\text{MgN}$ fail.
  - `test_pure_metallic_alloys_accepted`: Verifies metallic alloys are accepted as `METALLIC_ALLOY_ACCEPTED`.
  - `test_pnictides_carbides_and_borides_classification`: Verifies MP structural evidence and indeterminate mixed bonding as `UNKNOWN`.
  - `test_legitimate_mixed_valence_and_nonstoichiometries_pass`: Confirms $\text{Fe}_3\text{O}_4$, $\text{Co}_3\text{O}_4$, $\text{Ba}_3\text{NaIr}_2\text{O}_9$, NMC pass.
  - `test_guard_unconditionally_blocks_unphysical_or_disadvantaged_routes`: Confirms guard blocking.
- **Repository Full Test Suite:** All 151 tests passed.
