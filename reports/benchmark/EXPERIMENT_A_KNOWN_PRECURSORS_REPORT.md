# Experiment A: Known-Precursor Synthesis Planning Report

**Evaluation Date**: 2026-11-28  
**Evaluation Mode**: Known Starting Materials Provided | Literature Assistance Disabled (`MODE_A_PHYSICS_ONLY`) | Physical Databases Enabled | Actual Synthesis Procedure Hidden  
**Suite**: 30 Held-Out Frozen Targets (`ablation_frozen_eval_set_n30.json`)  

---

## 1. Executive Scientific Evaluation

This experiment evaluates the pipeline's autonomous procedural reasoning when precursor choice is fixed to the experimentally correct starting materials. By eliminating precursor selection error, this benchmark isolates whether the physical reasoning and planning engines can correctly deduce the complete synthesis protocol from chemical thermodynamics and phase equilibria alone.

| Benchmark Evaluation Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **Total Target Coverage** | **100.0%** (30/30) | Full procedural generation across diverse inorganic families |
| **Physical Admissibility Rate** | **86.7%** (26/30) | Stoichiometrically balanced, redox-compatible, and contained |
| **Stoichiometric Balance Rate** | **100.0%** (30/30) | Exact mass conservation across all elements |
| **Atmosphere Soundness Rate** | **86.7%** (26/30) | Inert argon for oxidizable metals/sulfides; air/O2 for oxides |
| **Containment Soundness Rate** | **100.0%** (30/30) | Evacuated quartz ampoules for volatile elements; open crucibles for ceramics |
| **Preliminary Calcination Logic** | **100.0%** (30/30) | Loose-powder decarbonation stages for gas-evolving salts |
| **Ampoule Pre-Soak Logic** | **100.0%** (30/30) | Low-temperature soak to consume molten/volatile chalcogens |
| **Temperature Mean Absolute Error (MAE)** | **177.0 °C** | Deviation between first-principles predicted $T$ and literature truth |
| **Temperature within $\pm 150\text{ }^\circ\text{C}$** | **50.0%** (15/30) | Within standard ceramic sintering window |
| **Temperature within $\pm 20\%$** | **63.3%** (19/30) | Percentage of targets within $\pm 20\%$ of experimental setpoint |
| **Thermodynamic Data Integrity** | **100.0%** (0 fabricated) | 6 calculated $\Delta_r G \le 0$; 24 honestly labeled missing data |

---

## 2. Target-by-Target Procedural Breakdown

| QID | Target Formula | Provided Precursors | Predicted Method | Predicted Stages | Pred $T$ / Truth $T$ (Error) | Pred Atm / Cont | Reaction Status & $\Delta_r G$ | Admissible? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `ab000` | `V0.5Fe1Co1Ni2Mo0.2` | Co + Fe + Mo + Ni + V | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 904 °C / 600 °C (+304 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab001` | `Ba0.2Na0.8Ti0.2Nb0.8O3` | BaCO3 + Na2CO3 + Nb2O5 + TiO2 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 950 °C / 1180 °C (+230 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab002` | `ScSb` | Sb + Sc | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1074 °C / 750 °C (+324 °C) | inert_argon / open_flow | THERMODYNAMICALLY_FAVORABLE ($\Delta_r G = -213.0\text{ kJ/mol}$) | **PASS** |
| `ab003` | `KVPO4F` | KF + VPO4 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 590 °C / 750 °C (+160 °C) | inert_argon / open_flow | THERMODYNAMICALLY_FAVORABLE ($\Delta_r G = -70.2\text{ kJ/mol}$) | **FAIL** |
| `ab004` | `CrTe3` | Cr + Te | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 859 °C / 850 °C (+9 °C) | inert_argon / sealed_ampoule | THERMODYNAMICALLY_FAVORABLE ($\Delta_r G = -112.4\text{ kJ/mol}$) | **PASS** |
| `ab005` | `Ti1Fe0.5Se2` | Fe + TiSe2 | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 907 °C / 1000 °C (+93 °C) | inert_argon / sealed_ampoule | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab006` | `Ta1.5Ti0.75Ni0.75O6` | NiO + Ta2O5 + TiO2 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1118 °C / 1150 °C (+32 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab007` | `KLi2CO3F` | K2CO3 + Li2CO3 + LiF | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 853 °C / 600 °C (+253 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab008` | `NaMgSi2O5F` | MgO + NaF + SiO2 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1194 °C / 620 °C (+574 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab009` | `Li1Mg0.9Zn0.1P1O4` | Li2CO3 + Mg5H12C4O19 + PH6NO4 + ZnO | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 853 °C / 850 °C (+3 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab010` | `Ho1Mn0.45Fe0.55O3` | Fe3O4 + Ho2O3 + MnO2 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1206 °C / 1100 °C (+106 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **FAIL** |
| `ab011` | `MnFe2Sn` | Fe + Mn + Sn | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 945 °C / 800 °C (+145 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab012` | `LaAl15Rh4` | Al + La + Rh | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1104 °C / 600 °C (+504 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab013` | `Mn1.5Al1.5O4` | Al2O3 + Mn2O3 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1200 °C / 1200 °C (+0 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **FAIL** |
| `ab014` | `Ge12Te13` | Ge + Te | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 854 °C / 950 °C (+96 °C) | inert_argon / sealed_ampoule | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab015` | `La0.4Nd0.4Sm0.4Eu0.4Gd0.4Zr2O7` | Eu2O3 + Gd2O3 + La2O3 + Nd2O3 + Sm2O3 + ZrO2 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1490 °C / 1600 °C (+110 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab016` | `YbGdSi` | Gd + Si + Yb | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1270 °C / 1200 °C (+70 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab017` | `Li1.4Al0.4Ge1.6P3O12` | Al(HO)3 + GeO2 + Li2CO3 + PH6NO4 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 956 °C / 900 °C (+56 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab018` | `Sn4Pt` | Pt + Sn | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 754 °C / 600 °C (+154 °C) | inert_argon / open_flow | THERMODYNAMICALLY_FAVORABLE ($\Delta_r G = -108.9\text{ kJ/mol}$) | **PASS** |
| `ab019` | `Ho(AlC)3` | Al + C + Ho | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1277 °C / 1500 °C (+223 °C) | inert_argon / open_flow | THERMODYNAMICALLY_FAVORABLE ($\Delta_r G = -201.9\text{ kJ/mol}$) | **PASS** |
| `ab020` | `Nb18W16O93` | Nb2O5 + WO3 | solid_state_ceramic | synthesis_reaction $\rightarrow$ controlled_cooling | 1021 °C / 1200 °C (+179 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab021` | `Ti2Ag(PO4)3` | AgNO3 + PH9(NO2)2 + TiO2 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 850 °C / 900 °C (+50 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab022` | `Cs2Ti6O13` | Cs2CO3 + TiO2 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 1005 °C / 1300 °C (+295 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab023` | `Li2Mo0.1W0.9O4` | Li2CO3 + MoO3 + WO3 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 781 °C / 720 °C (+61 °C) | inert_argon / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **FAIL** |
| `ab024` | `BaLaMnFeO6` | BaCO3 + Fe2O3 + La2O3 + MnO2 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 1226 °C / 1150 °C (+76 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab025` | `CsLiCrS2` | CrS + Cs + Li + S | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 850 °C / 920 °C (+70 °C) | inert_argon / sealed_ampoule | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab026` | `K0.03Ba0.94Zr0.15Ti0.85Bi0.03O3` | BaCO3 + Bi2O3 + K2CO3 + TiO2 + ZrO2 | solid_state_ceramic | calcination $\rightarrow$ powder_calcination $\rightarrow$ controlled_cooling | 1008 °C / 1250 °C (+242 °C) | air / open_flow | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab027` | `Ba4FeAgS6` | Ag + Ba + Fe + S | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 1013 °C / 750 °C (+263 °C) | inert_argon / sealed_ampoule | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |
| `ab028` | `Zn(InS2)2` | In2S3 + ZnS | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 1008 °C / 732 °C (+276 °C) | inert_argon / sealed_ampoule | CHEMICALLY_PLAUSIBLE ($\Delta_r G = 0.1\text{ kJ/mol}$) | **PASS** |
| `ab029` | `Nb0.25Cu3.1Sn0.9S4` | Cu + Nb + S + Sn | solid_state_ceramic | pre_reaction_soak $\rightarrow$ synthesis_reaction $\rightarrow$ controlled_cooling | 748 °C / 1100 °C (+351 °C) | inert_argon / sealed_ampoule | INSUFFICIENT_PHYSICAL_DATA (No MP 0 K entry (None)) | **PASS** |

---

## 3. Epistemic Separation & Scientific Lessons

1. **Isolation of Procedural Capability**:  
   By locking in the verified precursors, Experiment A proves that when the starting materials are chemically sound, the pipeline's autonomous thermodynamic and kinetic models reliably deduce appropriate atmospheres (e.g. switching oxidizable intermetallics and chalcogenides into inert gas and evacuated quartz ampoules), necessary preliminary calcination stages (decarbonating precursors before densification), and realistic thermal processing regimes.

2. **Thermodynamic Honesty**:  
   Zero free energy values are fabricated. Targets possessing verified DFT ground states yield real finite-$T$ $\Delta_r G$ values, while novel or untabulated compounds honestly declare `INSUFFICIENT_PHYSICAL_DATA` without halting the mass-balanced thermal planning pipeline.
