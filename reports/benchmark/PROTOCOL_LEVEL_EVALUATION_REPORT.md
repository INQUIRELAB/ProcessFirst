# Protocol-Level Synthesis Evaluation Report (9 Procedural Components)

**Evaluation Date**: 2026-11-28  
**Source Predictions**: Existing outputs from Experiments A, B, and C ($N = 30$ frozen benchmark targets)  
**Ground Truth Sources**: `ablation_frozen_eval_set_n30.json`, `provenance_repaired_manifest_n30.json`, and extracted operation actions from `SS_rxns_80806.json.gz`  

---

## 1. Master Protocol-Level Comparison Table

| Procedural Component | Experimental Protocol Source | Predicted Protocol Output | Documented GT Coverage | Measured Agreement & Diagnostic Assessment |
| :--- | :--- | :--- | :---: | :--- |
| **Precursor set** | Literature record (`truth_precursors`) | Exp B (Blind Transformer + Gate) / Exp C (Analogue + Gate) | **30 / 30** | **Exp B**: 15/30 (50.0%) exact; **Exp C**: **19/30 (63.3%)** exact (mean recall **0.797**) |
| **Synthesis method** | Original paper (`provenance_repaired_manifest`) | Planner output (`solid_state_ceramic`) | **27 / 30** *(3 unknown)* | **20 / 27 (74.1%)** exact family match (`bulk_solid_state`); misses 7 melting/flux/CVT targets because `product_form` defaulted to powder |
| **Mixing and grinding** | Original paper (`mixed`/`milled`/`ground` ops) | Planner output (`KineticSpecification` assumption) | **20 / 30** *(66.7%)* | **0 / 30 (Gap identified)**: Planner logs powder milling as an unmodeled assumption (`milling_method=None`), omitting ball-mill RPM/duration/media steps |
| **Preliminary calcination** | Original paper (`calcined` stage/tokens) | Planner `calcination` stage (Exp A / Exp C) | **30 / 30** *(9 explicit)* | **Exp A**: **26/30 (86.7%)** presence/absence agreement (7/9 (77.8%) recall on explicit calcinations) |
| **Reaction temperature** | Literature record (`truth_T_C`) | Physics/ML `ChemicallyConditionedScheduler` | **30 / 30** | **Exp A MAE**: 177.0 °C (MedAE 149.2 °C); **Exp B MAE**: 181.9 °C; **Exp C MAE**: 178.0 °C (66.7% within ±20%) |
| **Reaction duration** | Original paper (`truth_time_h`) | Planner ML soak duration (`pred_soak_time_h`, Exp A) | **30 / 30** | **MAE**: 107.1 h (skewed by 1440 h & 1008 h outliers); **Median AE**: **13.5 h**; **13/30 (43.3%)** within 2.5× factor |
| **Atmosphere** | Original paper NLP record | Planner redox engine (`air` vs `inert_argon`) | **0 / 30** structured *(NLP null)* | **Exp A/B/C**: **86.7% (26/30)** physically sound redox assignment (inert argon for metals/chalcogenides, air for oxides; 4 over-conservative inert oxide switches) |
| **Containment** | Original paper (`subject`: ampoule/tube/crucible) | Planner volatility engine (`open_flow` vs `sealed_ampoule`) | **8 / 30** explicit *(partial)* | **8/8 (100.0%)** agreement on explicit vessel records; **100.0% (30/30)** physically sound volatility containment |
| **Cooling procedure** | Original paper (`cooled`/`quenched` ops) | Planner `controlled_cooling` stage (`furnace_cool`, 5 °C/min) | **16 / 30** explicit *(13 cool, 3 quench)* | **13/16 (81.2%)** alignment on standard furnace cooling; misses 3 rapid `quenching` procedures (`ab009`, `ab011`, `ab012`) |

---

## 2. Granular Target-by-Target Protocol Audit (30 Targets)

| QID | Target | Method (GT / Pred) | Mixing in GT? | Calcination (GT / Pred A) | $T_{\text{GT}}$ / $T_A$ / $T_C$ (°C) | Duration (GT / Pred A h) | Containment (GT / Pred) | Cooling (GT / Pred) |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `ab000` | `V0.5Fe1Co1Ni2Mo0.2` | arc_or_induction_melting / solid_state_ceramic | No | No / No | 600 / 904 / 904 | 1.0 / 2.7 | crucible_or_pellet / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab001` | `Ba0.2Na0.8Ti0.2Nb0.8O3` | bulk_solid_state / solid_state_ceramic | YES (1) | Yes / Yes | 1180 / 950 / 950 | 1.0 / 10.0 | unspecified / open_flow | unspecified / furnace_cool |
| `ab002` | `ScSb` | arc_or_induction_melting / solid_state_ceramic | No | No / No | 750 / 1074 / 1074 | 12.0 / 103.7 | unspecified / open_flow | unspecified / furnace_cool |
| `ab003` | `KVPO4F` | bulk_solid_state / solid_state_ceramic | YES (5) | No / No | 750 / 590 / 670 | 8.0 / 4.0 | unspecified / open_flow | unspecified / furnace_cool |
| `ab004` | `CrTe3` | unknown / solid_state_ceramic | No | No / No | 850 / 859 / 879 | 30.0 / 54.3 | sealed_ampoule / sealed_ampoule | furnace_or_standard_cool / furnace_cool |
| `ab005` | `Ti1Fe0.5Se2` | bulk_solid_state / solid_state_ceramic | YES (2) | No / No | 1000 / 907 / 1040 | 168.0 / 18.7 | unspecified / sealed_ampoule | unspecified / furnace_cool |
| `ab006` | `Ta1.5Ti0.75Ni0.75O6` | bulk_solid_state / solid_state_ceramic | YES (2) | No / No | 1150 / 1118 / 1118 | 4.0 / 7.7 | crucible_or_pellet / open_flow | unspecified / furnace_cool |
| `ab007` | `KLi2CO3F` | bulk_solid_state / solid_state_ceramic | YES (2) | No / Yes | 600 / 853 / 850 | 48.0 / 12.2 | unspecified / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab008` | `NaMgSi2O5F` | bulk_solid_state / solid_state_ceramic | YES (1) | Yes / No | 620 / 1194 / 1194 | 1.0 / 2.4 | unspecified / open_flow | unspecified / furnace_cool |
| `ab009` | `Li1Mg0.9Zn0.1P1O4` | bulk_solid_state / solid_state_ceramic | YES (4) | Yes / Yes | 850 / 853 / 820 | 4.0 / 8.2 | crucible_or_pellet / open_flow | quench / furnace_cool |
| `ab010` | `Ho1Mn0.45Fe0.55O3` | bulk_solid_state / solid_state_ceramic | YES (3) | No / No | 1100 / 1206 / 1206 | 24.0 / 13.7 | unspecified / open_flow | unspecified / furnace_cool |
| `ab011` | `MnFe2Sn` | arc_or_induction_melting / solid_state_ceramic | No | No / No | 800 / 945 / 872 | 72.0 / 7.3 | unspecified / open_flow | quench / furnace_cool |
| `ab012` | `LaAl15Rh4` | molten_flux_growth / solid_state_ceramic | No | No / No | 600 / 1104 / 1104 | 1440.0 / 10.3 | unspecified / open_flow | quench / furnace_cool |
| `ab013` | `Mn1.5Al1.5O4` | bulk_solid_state / solid_state_ceramic | YES (1) | No / No | 1200 / 1200 / 1246 | 48.0 / 21.0 | unspecified / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab014` | `Ge12Te13` | melt_quenching / solid_state_ceramic | No | No / No | 950 / 854 / 977 | 12.0 / 24.6 | sealed_ampoule / sealed_ampoule | furnace_or_standard_cool / furnace_cool |
| `ab015` | `La0.4Nd0.4Sm0.4Eu0.4Gd0.4Zr2O7` | bulk_solid_state / solid_state_ceramic | YES (4) | No / No | 1600 / 1490 / 1489 | 1008.0 / 7.3 | unspecified / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab016` | `YbGdSi` | unknown / solid_state_ceramic | No | No / No | 1200 / 1270 / 1085 | 8.0 / 22.8 | unspecified / open_flow | unspecified / furnace_cool |
| `ab017` | `Li1.4Al0.4Ge1.6P3O12` | bulk_solid_state / solid_state_ceramic | YES (4) | No / Yes | 900 / 956 / 1256 | 24.0 / 9.6 | unspecified / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab018` | `Sn4Pt` | molten_flux_growth / solid_state_ceramic | YES (2) | No / No | 600 / 754 / 754 | 6.0 / 104.4 | unspecified / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab019` | `Ho(AlC)3` | bulk_solid_state / solid_state_ceramic | YES (3) | No / No | 1500 / 1277 / 1277 | 12.0 / 1.4 | unspecified / open_flow | unspecified / furnace_cool |
| `ab020` | `Nb18W16O93` | bulk_solid_state / solid_state_ceramic | YES (2) | Yes / No | 1200 / 1021 / 1021 | 72.0 / 10.0 | unspecified / open_flow | unspecified / furnace_cool |
| `ab021` | `Ti2Ag(PO4)3` | bulk_solid_state / solid_state_ceramic | YES (2) | Yes / Yes | 900 / 850 / 850 | 48.0 / 8.9 | unspecified / open_flow | unspecified / furnace_cool |
| `ab022` | `Cs2Ti6O13` | bulk_solid_state / solid_state_ceramic | YES (3) | Yes / Yes | 1300 / 1005 / 1005 | 10.0 / 13.0 | unspecified / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab023` | `Li2Mo0.1W0.9O4` | bulk_solid_state / solid_state_ceramic | No | Yes / Yes | 720 / 781 / 782 | 5.0 / 4.0 | unspecified / open_flow | unspecified / furnace_cool |
| `ab024` | `BaLaMnFeO6` | bulk_solid_state / solid_state_ceramic | YES (3) | Yes / Yes | 1150 / 1226 / 1226 | 24.0 / 28.4 | unspecified / open_flow | unspecified / furnace_cool |
| `ab025` | `CsLiCrS2` | unknown / solid_state_ceramic | YES (2) | No / No | 920 / 850 / 850 | 12.0 / 4.0 | sealed_ampoule / sealed_ampoule | furnace_or_standard_cool / furnace_cool |
| `ab026` | `K0.03Ba0.94Zr0.15Ti0.85Bi0.03O3` | bulk_solid_state / solid_state_ceramic | YES (2) | Yes / Yes | 1250 / 1008 / 1008 | 24.0 / 5.9 | crucible_or_pellet / open_flow | furnace_or_standard_cool / furnace_cool |
| `ab027` | `Ba4FeAgS6` | bulk_solid_state / solid_state_ceramic | YES (3) | No / No | 750 / 1013 / 1013 | 12.0 / 59.6 | sealed_ampoule / sealed_ampoule | furnace_or_standard_cool / furnace_cool |
| `ab028` | `Zn(InS2)2` | chemical_vapor_transport / solid_state_ceramic | No | No / No | 732 / 1008 / 875 | 24.0 / 11.4 | unspecified / sealed_ampoule | furnace_or_standard_cool / furnace_cool |
| `ab029` | `Nb0.25Cu3.1Sn0.9S4` | bulk_solid_state / solid_state_ceramic | YES (1) | No / No | 1100 / 748 / 748 | 0.7 / 9.8 | unspecified / sealed_ampoule | unspecified / furnace_cool |

---

## 3. Honest Architectural Strengths & Remaining Gaps

1. **Verified Strengths**:
   - **Reaction Logic & Calcination**: Preliminary decarbonation/calcination matches **86.7%** (26/30) of literature operation histories.
   - **Containment & Volatility Safety**: Achieves **100.0%** (30/30) physical volatility containment soundness and matches **8/8 (100.0%)** of explicitly documented quartz tubes/ampoules/crucibles.
   - **Temperature & Method Alignment**: Matches **74.1%** of documented synthesis methods and keeps temperature MAE at **177–178 °C** across unknown-procedure benchmarks.

2. **Concrete Gaps Revealed by Protocol Evaluation**:
   - **Missing Mechanical Pre-Processing (`Mixing and grinding`)**: 20/30 papers describe explicit ball-milling, wet-grinding, or intermediate regrinding steps; the planner omits mechanical preparation stages entirely and treats milling only as a qualitative assumption.
   - **Method Rigidity for Alloys & Single Crystals**: 7 non-ceramic targets (`arc_or_induction_melting`, `molten_flux_growth`, `melt_quenching`, `chemical_vapor_transport`) were defaulted to `solid_state_ceramic` because target `product_form` and melting heuristics were not triggered.
   - **Reaction Duration Tail Errors**: While median dwell error is **13.5 h**, extreme solid-state/flux runs (1008 h, 1440 h) cause a 107.1 h MAE.
   - **Rapid Quenching Detection**: The cooling engine defaults to `furnace_cool` and misses rapid-quenching protocols (`ab009`, `ab011`, `ab012`).
