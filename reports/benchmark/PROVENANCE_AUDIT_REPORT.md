# Deterministic Benchmark Provenance and Evaluation Audit Report

## 1. Executive Summary & Formal Verdict

Following the scientific provenance audit of the **30-target frozen ablation benchmark** (`reports/benchmark/ablation_frozen_eval_set_n30.json`), a complete architectural repair of benchmark provenance and condition attribution was implemented across the synthesis planning pipeline.

The investigation resolved the two primary failure modes:
1. **Report Generation Fabrication:** The previous report generator hallucinated 29 of 30 DOIs. Benchmark reporting is now **100% deterministic**, programmatically binding every table row to the frozen manifest and verified publisher metadata from Crossref.
2. **Paper-Level vs. Reaction-Level Condition Attribution:** Dataset B's practice of pooling operations across entire papers (`conditions_scope = "paper"`) and taking `max(temps)` has been replaced by a **reaction-stage attribution procedure** that isolates calcination, sintering, melting, crystal growth, flux decanting, and testing temperatures.

### Provenance Audit Breakdown (N = 30)

| Classification Status | Count | Percentage | Description |
|:---|:---:|:---:|:---|
| **`VERIFIED_REACTION_LEVEL`** | **17** | **56.7%** | Bulk solid-state synthesis with explicit balanced reaction and reaction-specific thermal stage. |
| **`VERIFIED_MATERIAL_ONLY`** | **3** | **10.0%** | Genuine bulk solid-state material, but reaction-specific condition attribution or precursors are unlinked. |
| **`OUT_OF_SCOPE`** | **7** | **23.3%** | Non-solid-state routes (3 arc/induction melting, 2 flux crystal growth, 1 melt-quench, 1 CVT crystal). |
| **`EXTRACTION_CORRUPTION`** | **3** | **10.0%** | Text-mining artifacts (omitted elements in `YbGdSi`, phantom `CsLiCrS2`, ghost `CrTe3` from doped crystal). |
| **Total** | **30** | **100.0%** | Original denominator preserved without cherry-picking or replacement. |

> [!CAUTION]
> **Formal Evaluation Status: `UNVERIFIED`**
> Because 33.3% (10/30) of the held-out benchmark targets suffer from chemical extraction corruption or non-solid-state scope violations, the primary controlled ablation metrics cannot be cited as verified solid-state synthesis performance. The four-arm outputs on the verified subsets are provided below as a clearly designated post-hoc diagnostic sensitivity analysis, not as an untouched blind benchmark.

---

## 2. Deterministic 30-Target Provenance Table

Every DOI, target formula, and record ID in the table below is copied directly from verified structured artifacts. Zero entries are generated or reconstructed by an LLM.

| QID | Target Formula | Family | Verified Source DOI | Publisher Title (Crossref) | Source Record ID | Synthesis Method | Attributed T (°C) | Stage | Eligibility Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ab000` | `V0.5Fe1Co1Ni2Mo0.2` | other | [10.1016/j.actamat.2021.116982](https://doi.org/10.1016/j.actamat.2021.116982) | Mechanical properties and deformation mechanism... | `B:47587` | `arc_or_induction_melting` | 600.0 | synthesis_reaction | **`OUT_OF_SCOPE`** |
| `ab001` | `Ba0.2Na0.8Ti0.2Nb0.8O3` | oxide | [10.1016/j.matchemphys.2019.121794](https://doi.org/10.1016/j.matchemphys.2019.121794) | Evidence of the stable existence of a morphotro... | `B:49212` | `bulk_solid_state` | 1179.8 | calcination | **`VERIFIED_REACTION_LEVEL`** |
| `ab002` | `ScSb` | other | [10.1016/j.optmat.2022.112466](https://doi.org/10.1016/j.optmat.2022.112466) | Spectral characteristics and electronic structu... | `B:49636` | `arc_or_induction_melting` | 750.0 | UNKNOWN | **`OUT_OF_SCOPE`** |
| `ab003` | `KVPO4F` | oxide | [10.1016/j.ensm.2023.02.007](https://doi.org/10.1016/j.ensm.2023.02.007) | Effects of cation and anion substitution in KVP... | `B:30300` | `bulk_solid_state` | 750.0 | sintering | **`VERIFIED_MATERIAL_ONLY`** |
| `ab004` | `CrTe3` | selenide_telluride | [10.1088/1361-648x/ab73a7](https://doi.org/10.1088/1361-648x/ab73a7) | Single crystal growth and ferromagnetism of Cr-... | `B:30926` | `unknown` | 850.0 | synthesis_reaction | **`EXTRACTION_CORRUPTION`** |
| `ab005` | `Ti1Fe0.5Se2` | selenide_telluride | [10.1016/j.jallcom.2019.153016](https://doi.org/10.1016/j.jallcom.2019.153016) | Thermal disorder in the Fe0.5TiSe2 | `B:11946` | `bulk_solid_state` | 1000.0 | synthesis_reaction | **`VERIFIED_REACTION_LEVEL`** |
| `ab006` | `Ta1.5Ti0.75Ni0.75O6` | oxide | [10.1016/j.jeurceramsoc.2019.11.086](https://doi.org/10.1016/j.jeurceramsoc.2019.11.086) | Structure, bond characteristics and microwave d... | `B:29577` | `bulk_solid_state` | 1150.0 | sintering | **`VERIFIED_REACTION_LEVEL`** |
| `ab007` | `KLi2CO3F` | oxide | [10.1039/d2qi00625a](https://doi.org/10.1039/d2qi00625a) | KLi                     <sub>2</sub>           ... | `B:52097` | `bulk_solid_state` | 600.0 | synthesis_reaction | **`VERIFIED_REACTION_LEVEL`** |
| `ab008` | `NaMgSi2O5F` | oxide | [10.1016/j.clay.2022.106670](https://doi.org/10.1016/j.clay.2022.106670) | Synthesis and ionic conductivity of novel high ... | `B:22667` | `bulk_solid_state` | 620.0 | calcination | **`VERIFIED_REACTION_LEVEL`** |
| `ab009` | `Li1Mg0.9Zn0.1P1O4` | oxide | [10.1016/j.jallcom.2020.156212](https://doi.org/10.1016/j.jallcom.2020.156212) | Influence of CaO–B2O3–SiO2 crystallizable glass... | `B:24958` | `bulk_solid_state` | 850.0 | sintering | **`VERIFIED_MATERIAL_ONLY`** |
| `ab010` | `Ho1Mn0.45Fe0.55O3` | oxide | [10.1016/j.jmmm.2020.166415](https://doi.org/10.1016/j.jmmm.2020.166415) | Near room temperature spin reorientation and te... | `B:66870` | `bulk_solid_state` | 1099.8 | sintering | **`VERIFIED_REACTION_LEVEL`** |
| `ab011` | `MnFe2Sn` | other | [10.1063/1.5127671](https://doi.org/10.1063/1.5127671) | Electronic, magnetic, and structural properties... | `B:16209` | `arc_or_induction_melting` | 800.0 | UNKNOWN | **`OUT_OF_SCOPE`** |
| `ab012` | `LaAl15Rh4` | other | [10.1016/j.jallcom.2019.04.026](https://doi.org/10.1016/j.jallcom.2019.04.026) | New ternary aluminides RERh4Al15 (RE = La, Ce, ... | `B:16404` | `molten_flux_growth` | 600.0 | UNKNOWN | **`OUT_OF_SCOPE`** |
| `ab013` | `Mn1.5Al1.5O4` | oxide | [10.1007/s10948-020-05635-7](https://doi.org/10.1007/s10948-020-05635-7) | Interplay Between Cation Distribution and Magne... | `B:42747` | `bulk_solid_state` | 1200.0 | synthesis_reaction | **`VERIFIED_REACTION_LEVEL`** |
| `ab014` | `Ge12Te13` | selenide_telluride | [10.1016/j.ssnmr.2021.101751](https://doi.org/10.1016/j.ssnmr.2021.101751) | 125Te NMR for structural investigations in phas... | `B:10775` | `melt_quenching` | 950.0 | synthesis_reaction | **`OUT_OF_SCOPE`** |
| `ab015` | `La0.4Nd0.4Sm0.4Eu0.4Gd0.4Zr2O7` | oxide | [10.1016/j.jeurceramsoc.2023.01.029](https://doi.org/10.1016/j.jeurceramsoc.2023.01.029) | Reactive flash sintering of high-entropy oxide ... | `B:44619` | `bulk_solid_state` | 1600.0 | sintering | **`VERIFIED_REACTION_LEVEL`** |
| `ab016` | `YbGdSi` | other | [10.1016/j.ceramint.2021.03.213](https://doi.org/10.1016/j.ceramint.2021.03.213) | Environmental effects on degradation behavior i... | `B:47720` | `unknown` | 1200.0 | synthesis_reaction | **`EXTRACTION_CORRUPTION`** |
| `ab017` | `Li1.4Al0.4Ge1.6P3O12` | oxide | [10.1149/2.1321902jes](https://doi.org/10.1149/2.1321902jes) | Free-Standing PEO/LiTFSI/LAGP Composite Electro... | `B:12186` | `bulk_solid_state` | 900.0 | synthesis_reaction | **`VERIFIED_REACTION_LEVEL`** |
| `ab018` | `Sn4Pt` | other | [10.1039/c9ta10097k](https://doi.org/10.1039/c9ta10097k) | Efficient hydrogen evolution reaction with plat... | `B:33753` | `molten_flux_growth` | 600.0 | synthesis_reaction | **`OUT_OF_SCOPE`** |
| `ab019` | `Ho(AlC)3` | other | [10.1016/j.jmmm.2021.168445](https://doi.org/10.1016/j.jmmm.2021.168445) | Magnetic phase transition and magnetic properti... | `B:55682` | `bulk_solid_state` | 1499.8 | synthesis_reaction | **`VERIFIED_REACTION_LEVEL`** |
| `ab020` | `Nb18W16O93` | oxide | [10.1016/j.jpowsour.2020.228898](https://doi.org/10.1016/j.jpowsour.2020.228898) | Enhanced lithiation dynamics in nanostructured ... | `B:61557` | `bulk_solid_state` | 1199.8 | calcination | **`VERIFIED_REACTION_LEVEL`** |
| `ab021` | `Ti2Ag(PO4)3` | oxide | [10.1016/j.jece.2021.106939](https://doi.org/10.1016/j.jece.2021.106939) | Self-supported Ag nanoparticles on AgTi2(PO4)3 ... | `B:73442` | `bulk_solid_state` | 900.0 | calcination | **`VERIFIED_MATERIAL_ONLY`** |
| `ab022` | `Cs2Ti6O13` | oxide | [10.1039/d1dt00922b](https://doi.org/10.1039/d1dt00922b) | Alkali hexatitanate photocatalysts with various... | `B:25095` | `bulk_solid_state` | 999.9 | calcination | **`VERIFIED_REACTION_LEVEL`** |
| `ab023` | `Li2Mo0.1W0.9O4` | oxide | [10.1016/j.physb.2021.412880](https://doi.org/10.1016/j.physb.2021.412880) | Heat capacity of lithium tungsten oxide doped b... | `B:80019` | `bulk_solid_state` | 720.0 | synthesis_reaction | **`VERIFIED_REACTION_LEVEL`** |
| `ab024` | `BaLaMnFeO6` | oxide | [10.1063/1.5144153](https://doi.org/10.1063/1.5144153) | Analysis of the magnetic and magnetocaloric pro... | `B:49862` | `bulk_solid_state` | 1150.0 | sintering | **`VERIFIED_REACTION_LEVEL`** |
| `ab025` | `CsLiCrS2` | sulfide | [10.1039/c9dt03657a](https://doi.org/10.1039/c9dt03657a) | New layered chromium chalcogenides CsLiCrSe    ... | `B:77364` | `unknown` | 919.9 | synthesis_reaction | **`EXTRACTION_CORRUPTION`** |
| `ab026` | `K0.03Ba0.94Zr0.15Ti0.85Bi0.03O3` | oxide | [10.1016/j.materresbull.2019.02.004](https://doi.org/10.1016/j.materresbull.2019.02.004) | Enhanced energy storage performance of Ba0.94(B... | `B:32142` | `bulk_solid_state` | 1250.0 | sintering | **`VERIFIED_REACTION_LEVEL`** |
| `ab027` | `Ba4FeAgS6` | sulfide | [10.1039/d2dt03209k](https://doi.org/10.1039/d2dt03209k) | Ba                     <sub>4</sub>            ... | `B:76032` | `bulk_solid_state` | 699.9 | sintering | **`VERIFIED_REACTION_LEVEL`** |
| `ab028` | `Zn(InS2)2` | sulfide | [10.1002/pssr.202000085](https://doi.org/10.1002/pssr.202000085) | Air‐Stable Wide‐Bandgap 2D Semiconductor ZnIn<s... | `B:75072` | `chemical_vapor_transport` | 732.0 | synthesis_reaction | **`OUT_OF_SCOPE`** |
| `ab029` | `Nb0.25Cu3.1Sn0.9S4` | sulfide | [10.1016/j.jssc.2022.122960](https://doi.org/10.1016/j.jssc.2022.122960) | Cu–S-based thermoelectric compounds with a spha... | `B:1739` | `bulk_solid_state` | 749.9 | sintering | **`VERIFIED_REACTION_LEVEL`** |

---

## 3. Full 4-Arm Ablation Metrics (Original Manifest, N = 30)

*Preserved for scientific transparency under formal `UNVERIFIED` status.*

| Metric | Arm A: LLM Only | Arm B: LLM + Precursor Expert | Arm C: LLM + Physics Checks | Arm D: Autonomous Planner |
| :--- | :---: | :---: | :---: | :---: |
| **Recommendation Coverage** | 30.00% | 93.33% | 6.67% | 76.67% |
| **Abstention Rate** | 70.00% | 6.67% | 93.33% | 16.67% |
| **Exact Precursor Match (Recs)** | 22.22% | 60.71% | 50.00% | 69.57% |
| **Exact Precursor Match (All)** | 6.67% | 56.67% | 3.33% | 53.33% |
| **Mean Precursor Recall** | 41.67% | 80.06% | 83.33% | 84.78% |
| **Median Absolute T Error** | 150.0 °C | 174.0 °C | 179.9 °C | 145.0 °C |
| **Mean Absolute T Error** | 206.6 °C | 188.5 °C | 179.9 °C | 152.1 °C |
| **Chemical Balancing Failures** | 1 | 2 | 0 | 0 |
| **Guard-Blocked Recs** | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **Physically Admissible Recs** | 55.56% | 75.00% | 100.00% | 100.00% |

---

## 4. Post-Hoc Diagnostic Sensitivity Analysis (Verified Subsets)

*Clearly designated as a post-hoc diagnostic sensitivity analysis; not an untouched blind test.*

### A. Reaction-Level Verified Subset (N = 17)
Targets with verified bulk solid-state powder routes, balanced ground-truth precursor sets, and isolated calcination/sintering stages:
`['ab001', 'ab005', 'ab006', 'ab007', 'ab008', 'ab010', 'ab013', 'ab015', 'ab017', 'ab019', 'ab020', 'ab022', 'ab023', 'ab024', 'ab026', 'ab027', 'ab029']`

*(Subset: N = 17 verified records. Clearly designated as a post-hoc diagnostic sensitivity analysis; not a blind test).* 

| Metric | Arm A: LLM Only | Arm B: LLM + Precursor Expert | Arm C: LLM + Physics Checks | Arm D: Autonomous Planner |
|:---|:---:|:---:|:---:|:---:|
| **Recommendation Coverage** | 29.4% | 100.0% | 11.8% | 82.4% |
| **Exact Precursor Match (Recs)** | 40.0% | 52.9% | 50.0% | 64.3% |
| **Exact Precursor Match (All Verified)** | 11.8% | 52.9% | 5.9% | 52.9% |
| **Mean Precursor Recall** | 53.3% | 77.9% | 83.3% | 81.5% |
| **Physically Admissible Recs** | 60.0% | 76.5% | 100.0% | 100.0% |
| **Median Absolute T Error** | 200.0 °C | 200.0 °C | 229.8 °C | 178.8 °C |

### B. All Bulk Solid-State Verified Subset (N = 20)
All genuine bulk solid-state compounds (including the 3 material-only records `ab003` $\text{KVPO}_4\text{F}$, `ab009` $\text{Li}_1\text{Mg}_{0.9}\text{Zn}_{0.1}\text{P}_1\text{O}_4$, and `ab021` $\text{Ti}_2\text{Ag}(\text{PO}_4)_3$):

*(Subset: N = 20 verified records. Clearly designated as a post-hoc diagnostic sensitivity analysis; not a blind test).* 

| Metric | Arm A: LLM Only | Arm B: LLM + Precursor Expert | Arm C: LLM + Physics Checks | Arm D: Autonomous Planner |
|:---|:---:|:---:|:---:|:---:|
| **Recommendation Coverage** | 40.0% | 100.0% | 10.0% | 80.0% |
| **Exact Precursor Match (Recs)** | 25.0% | 50.0% | 50.0% | 56.2% |
| **Exact Precursor Match (All Verified)** | 10.0% | 50.0% | 5.0% | 45.0% |
| **Mean Precursor Recall** | 40.6% | 77.1% | 83.3% | 78.1% |
| **Physically Admissible Recs** | 62.5% | 70.0% | 100.0% | 100.0% |
| **Median Absolute T Error** | 150.0 °C | 199.8 °C | 229.8 °C | 145.0 °C |

---

## 5. Architectural Pipeline Repairs Implemented

1. **`synthesis_planner/data/provenance_schema.py`:**
   - Strongly-typed `BenchmarkProvenanceRecord` ensuring immutable `record_id`, `raw_id`, source identifier, verified DOI, Crossref title, canonical target, literature precursors, and eligibility classification.
2. **`synthesis_planner/data/condition_attribution.py`:**
   - Multi-stage thermal taxonomy (`CALCINATION`, `SINTERING`, `SYNTHESIS_REACTION`, `ANNEALING`, `MELTING`, `CRYSTAL_GROWTH`, `FLUX_DECANTING`, `CHARACTERIZATION_TESTING`).
   - Filters out non-synthesis testing temperatures (e.g. tensile deformation at 600 °C in HEA alloys).
   - Preserves multiple thermal stages and marks ambiguous paper-level pooling as `conditions_scope = "paper"`.
3. **`synthesis_planner/data/eligibility_gate.py`:**
   - Explicit synthesis-method taxonomy (`SynthesisMethod`) and 5-tier eligibility gate (`BenchmarkEligibility`).
   - Rejects arc melting, flux growth, CVT, melt-quenching, and extraction corruptions from the bulk synthesis benchmark.
4. **`synthesis_planner/evaluation/report_generator.py`:**
   - Deterministic markdown table generator with cryptographic-style assertions preventing report finalization if inputs are incomplete, corrupted, or introduce unauthorized DOIs.
5. **Automated Regression Suite (`test_benchmark_provenance.py`):**
   - 7 passing regression tests verifying all provenance failure modes are blocked.
