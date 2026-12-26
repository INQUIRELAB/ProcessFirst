# Three-Experiment Synthesis Planning Benchmark Report (Experiments A, B, and C)

**Evaluation Date**: 2026-11-28  
**Suite**: 30 Held-Out Frozen Targets (`ablation_frozen_eval_set_n30.json`)  
**Design Objective**: Disentangle procedural physics reasoning (Exp A), blind end-to-end precursor + protocol generation (Exp B), and non-leaky knowledge-assisted analogue transfer (Exp C).

---

## 1. Three-Experiment Comparative Summary

| Evaluation Metric | Experiment A (Known Precursors, No Lit) | Experiment B (Blind End-to-End, No Lit) | Experiment C (Knowledge-Assisted, Non-Leaky Lit) |
| :--- | :---: | :---: | :---: |
| **Correct Precursor Set** | **Provided** | **Hidden** | **Hidden** |
| **Related Literature Retrieval** | **Disabled** | **Disabled** | **Enabled (DOI & Target Excluded)** |
| **Target Coverage** | **100.0%** (30/30) | **100.0%** (30/30) | **100.0%** (30/30) |
| **Top-1 Exact Precursor Match** | N/A (100% Provided) | **50.0%** (15/30) | **63.3%** (19/30) |
| **Mean Precursor Recall** | N/A (1.000 Provided) | **0.709** | **0.797** |
| **Stoichiometric Mass Balance** | **100.0%** | **100.0%** | **100.0%** |
| **Physical Admissibility Rate** | **86.7%** | **86.7%** | **86.7%** |
| **Atmosphere Soundness** | **86.7%** | **86.7%** | **86.7%** |
| **Containment Soundness** | **100.0%** | **100.0%** | **100.0%** |
| **Temperature MAE (°C)** | **177.0 °C** | **181.9 °C** | **178.0 °C** |
| **Temperature within $\pm 20\%$** | **63.3%** | **60.0%** | **66.7%** |
| **Analogue Precedent Selected** | 0 / 30 | 0 / 30 | **25 / 30** |
| **Reference DOI Leakage** | **0** | **0** | **0 (Strictly 0)** |

---

## 2. Target-by-Target Comparison: Experiment B vs. Experiment C

| QID | Target Formula | Exp B Precursors (Blind) | Exp B Exact/Rec | Exp C Precursors (Knowledge-Assisted) | Exp C Exact/Rec | Exp C Analogue Source | Exp B $T$ / Exp C $T$ / Truth $T$ |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| `ab000` | `V0.5Fe1Co1Ni2Mo0.2` | Co + Fe + Mo + Ni + V | YES (1.00) | Co + Fe + Mo + Ni + V | YES (1.00) | `KNOWLEDGE_ANALOGUE_Al2VCr2Fe55Co...` | 904 / 904 / 600 °C |
| `ab001` | `Ba0.2Na0.8Ti0.2Nb0.8O3` | Na2O + BaO + Nb2O5 + TiO2 | NO (0.50) | BaCO3 + Na2CO3 + Nb2O5 + TiO2 | YES (1.00) | `MECHANISM_TRANSFER_SrMoO4` | 850 / 950 / 1180 °C |
| `ab002` | `ScSb` | Sb + Sc | YES (1.00) | Sb + Sc | YES (1.00) | `RECIPE_TRANSFORMER` | 1074 / 1074 / 750 °C |
| `ab003` | `KVPO4F` | KF + PH6NO4 + V2O5 | NO (0.50) | KF + VPO4 | YES (1.00) | `KNOWLEDGE_ANALOGUE_K1V1P1O4.36F0.64` | 620 / 670 / 750 °C |
| `ab004` | `CrTe3` | Cr + Te | YES (1.00) | Cr + Te | YES (1.00) | `KNOWLEDGE_ANALOGUE_Cr0.04Ge0.94S...` | 859 / 879 / 850 °C |
| `ab005` | `Ti1Fe0.5Se2` | Fe + Se + Ti | NO (0.50) | Fe + Se + Ti | NO (0.50) | `KNOWLEDGE_ANALOGUE_Ti0.02Fe1Se1` | 1040 / 1040 / 1000 °C |
| `ab006` | `Ta1.5Ti0.75Ni0.75O6` | NiH12N2O12 + Ta2O5 + TiO2 | NO (0.67) | NiO + Ta2O5 + TiO2 | YES (1.00) | `MECHANISM_TRANSFER_NaNbO3` | 1118 / 1118 / 1150 °C |
| `ab007` | `KLi2CO3F` | KF + Li2CO3 | NO (0.33) | KF + Li2CO3 | NO (0.33) | `RECIPE_TRANSFORMER` | 850 / 850 / 600 °C |
| `ab008` | `NaMgSi2O5F` | MgO + NaF + SiO2 | YES (1.00) | MgO + NaF + SiO2 | YES (1.00) | `KNOWLEDGE_ANALOGUE_NaLiMg2Si4(O5F)2` | 1194 / 1194 / 620 °C |
| `ab009` | `Li1Mg0.9Zn0.1P1O4` | Li2CO3 + MgCO3 + ZnC2O4 + NH4H2PO4 | NO (0.50) | Li2CO3 + MgCO3 + ZnC2O4 + NH4H2PO4 | NO (0.50) | `CHEMICAL_REASONING_PHOSPHATE_DEC...` | 820 / 820 / 850 °C |
| `ab010` | `Ho1Mn0.45Fe0.55O3` | Fe2O3 + Ho2O3 + Mn2O3 | NO (0.33) | FeO + Ho2O3 + MnO | NO (0.33) | `MECHANISM_TRANSFER_BaTiO3` | 1210 / 1206 / 1100 °C |
| `ab011` | `MnFe2Sn` | Fe + Mn + Sn | YES (1.00) | Fe + Mn + Sn | YES (1.00) | `KNOWLEDGE_ANALOGUE_Mn2.8Fe0.2Sn1C1` | 945 / 872 / 800 °C |
| `ab012` | `LaAl15Rh4` | Al + La + Rh | YES (1.00) | Al + La + Rh | YES (1.00) | `KNOWLEDGE_ANALOGUE_La2(Al3Rh)3` | 1104 / 1104 / 600 °C |
| `ab013` | `Mn1.5Al1.5O4` | Al2O3 + MnCO3 | NO (0.50) | Al2O3 + MnO | NO (0.50) | `MECHANISM_TRANSFER_BaTiO3` | 1201 / 1246 / 1200 °C |
| `ab014` | `Ge12Te13` | Ge + Te | YES (1.00) | Ge + Te | YES (1.00) | `KNOWLEDGE_ANALOGUE_Ge4TeSe3` | 854 / 977 / 950 °C |
| `ab015` | `La0.4Nd0.4Sm0.4Eu0.4Gd0.4Zr2O7` | Eu2O3 + Gd2O3 + La2O3 + Nd2O3 + Sm2O3 + ZrO2 | YES (1.00) | EuO + Gd2O3 + La2O3 + Nd2O3 + Sm2O3 + ZrO2 | NO (0.83) | `MECHANISM_TRANSFER_BaTiO3` | 1490 / 1489 / 1600 °C |
| `ab016` | `YbGdSi` | Gd + Si + Yb | YES (1.00) | Gd + Si + Yb | YES (1.00) | `KNOWLEDGE_ANALOGUE_Yb30Gd14.5Ti0...` | 1270 / 1085 / 1200 °C |
| `ab017` | `Li1.4Al0.4Ge1.6P3O12` | Al2O3 + GeO + Li2CO3 + NH4H2PO4 | NO (0.50) | Al2O3 + GeO2 + Li2CO3 + PH8(NO2)2 | NO (0.50) | `KNOWLEDGE_ANALOGUE_Li1.5Al0.5Ge1...` | 1159 / 1256 / 900 °C |
| `ab018` | `Sn4Pt` | Pt + Sn | YES (1.00) | Pt + Sn | YES (1.00) | `KNOWLEDGE_ANALOGUE_Sn2Pt` | 754 / 754 / 600 °C |
| `ab019` | `Ho(AlC)3` | Al + C + Ho | YES (1.00) | Al + C + Ho | YES (1.00) | `RECIPE_TRANSFORMER` | 1277 / 1277 / 1500 °C |
| `ab020` | `Nb18W16O93` | Nb2O5 + WO3 | YES (1.00) | Nb2O5 + WO3 | YES (1.00) | `MECHANISM_TRANSFER_SrMoO4` | 1021 / 1021 / 1200 °C |
| `ab021` | `Ti2Ag(PO4)3` | AgC2O4 + TiO2 + NH4H2PO4 | NO (0.33) | AgC2O4 + TiO2 + NH4H2PO4 | NO (0.33) | `CHEMICAL_REASONING_PHOSPHATE_DEC...` | 850 / 850 / 900 °C |
| `ab022` | `Cs2Ti6O13` | Cs2CO3 + TiO2 | YES (1.00) | Cs2CO3 + TiO2 | YES (1.00) | `MECHANISM_TRANSFER_NaNbO3` | 1005 / 1005 / 1300 °C |
| `ab023` | `Li2Mo0.1W0.9O4` | Li2CO3 + MoO3 + WO3 | YES (1.00) | Li2CO3 + MoO2 + WO2 | NO (0.33) | `MECHANISM_TRANSFER_SrMoO4` | 781 / 782 / 720 °C |
| `ab024` | `BaLaMnFeO6` | BaO + Fe2O3 + La2O3 + MnO2 | NO (0.75) | BaCO3 + Fe2O3 + La2O3 + MnO2 | YES (1.00) | `MECHANISM_TRANSFER_SrMoO4` | 1251 / 1226 / 1150 °C |
| `ab025` | `CsLiCrS2` | CrS + Cs2S + Li2S | NO (0.25) | Cr + Cs + Li + S | NO (0.75) | `MECHANISM_TRANSFER_CuInS2` | 850 / 850 / 920 °C |
| `ab026` | `K0.03Ba0.94Zr0.15Ti0.85Bi0.03O3` | K2O + BaO + Bi2O3 + TiO2 + ZrO2 | NO (0.60) | BaCO3 + Bi2O3 + K2CO3 + TiO2 + ZrO2 | YES (1.00) | `MECHANISM_TRANSFER_BaTiO3` | 985 / 1008 / 1250 °C |
| `ab027` | `Ba4FeAgS6` | Ag2S + BaS + Fe2S3 | NO (0.00) | Ag + Ba + Fe + S | YES (1.00) | `MECHANISM_TRANSFER_CuInS2` | 997 / 1013 / 750 °C |
| `ab028` | `Zn(InS2)2` | In + Zn + S | NO (0.00) | In + S + Zn | NO (0.00) | `MECHANISM_TRANSFER_CuInS2` | 875 / 875 / 732 °C |
| `ab029` | `Nb0.25Cu3.1Sn0.9S4` | Cu + Nb + S + Sn | YES (1.00) | Cu + Nb + S + Sn | YES (1.00) | `MECHANISM_TRANSFER_CuInS2` | 748 / 748 / 1100 °C |

---

## 3. Diagnostic Conclusions

1. **Procedural Physics Baseline (Exp A)**: Given valid starting materials, the pipeline handles mass balance (100%), volatile ampoule sealing (100%), and thermal staging logic reliably.
2. **Blind End-to-End Bottlenecks (Exp B)**: Removing precursor hints requires `RecipeTransformer` and first-principles stoichiometry screening to identify valid starting salts and oxides without leakage.
3. **Impact of Non-Leaky Knowledge Retrieval (Exp C)**: Comparing Experiment C directly against Experiment B quantifies the net scientific benefit of transferring related experimental precedents (same crystal family / chemical system from independent DOIs) when the target paper and exact recipe are strictly excluded.
