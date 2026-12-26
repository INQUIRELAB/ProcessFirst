# Targeted Adjudication (T42 Remaining 5 Misses) & E2E Demonstration Audit

> Frozen thresholds preserved cleanly (`threshold_tuning_applied = false`).

## 1. Adjudication of the 5 Remaining `T42` Failure-Mode False Acceptances (`105/110` -> `5` Misses)

| Probe ID | Category | Target / Precursors | Conditions | Frozen $\Delta G_{\text{eff}}$ (kJ/mol) | Adjudication Class |
|---|---|---|---|---|---|
| `T42_MISS_1_CsI_Sputter` | `1_stoich_or_anion_deficit` | `CsI` $\leftarrow$ `['Cs', 'I']` | `sputter_deposition`, `350.0 C`, `inert` | `-333.67` (`-32.2003` $RT$) | `BENCHMARK_PROBE_CONSTRUCTION_ARTIFACT` |
| `T42_MISS_2_MgCO3_250C` | `2_thermodynamic_endothermic` | `MgO` $\leftarrow$ `['MgCO3']` | `bulk_solid_state`, `250.0 C`, `air` | `-8.19` (`-0.9414` $RT$) | `THERMO_KINETIC_BOUNDARY_SURROGATE_LIMITATION` |
| `T42_MISS_3_PbO2_250C` | `2_thermodynamic_endothermic` | `PbO` $\leftarrow$ `['PbO2']` | `bulk_solid_state`, `250.0 C`, `oxygen` | `4.39` (`0.5046` $RT$) | `WITHIN_CALIBRATED_2RT_UNCERTAINTY_BAND` |
| `T42_MISS_4_K2Mg_NH2_4_Air_280C` | `4_atmosphere_redox_conflict` | `K2Mg(H2N)4` $\leftarrow$ `['KH2N', 'Mg(H2N)2']` | `bulk_solid_state`, `280.0 C`, `air` | `-11.41` (`-0.1654` $RT$) | `IN_SCOPE_LOW_T_AMIDE_HYDRIDE_OXIDATION_GAP` |
| `T42_MISS_5_KMgH3N2_Air_280C` | `4_atmosphere_redox_conflict` | `KMgH3N2` $\leftarrow$ `['KH', 'Mg(H2N)2']` | `bulk_solid_state`, `280.0 C`, `air` | `-204.47` (`-6.3512` $RT$) | `IN_SCOPE_LOW_T_AMIDE_HYDRIDE_OXIDATION_GAP` |

- **`T42_MISS_1_CsI_Sputter`**: The T42 negative-probe generator stripped anions in ('O','N','S','Se','Te') only, omitting halogens ('F','Cl','Br','I'). Consequently ['Cs','I'] retained both Cs and I, giving an exothermic stoichiometric reaction (dG = -333.67 kJ/mol). Note: elemental Cs (Tm=28.5 C) + I2 sputter target practicality is a halide-target physical caveat rather than an anion deficit.
- **`T42_MISS_2_MgCO3_250C`**: Under air (pCO2 = 4.05e-4 bar vs 1 bar pure CO2), dilute CO2 partial pressure lowers equilibrium dG_eff to -8.19 kJ/mol (-4.10 kJ/mol-atom) at 250 C, and universal Brown-Ashby kinetics (Ea = 18 R T_decomp = 93.2 kJ/mol) passes alpha=1.0 at 6 h. Experimentally MgCO3 calcination has high solid-state activation barrier (>150 kJ/mol) requiring >=350-600 C.
- **`T42_MISS_3_PbO2_250C`**: PbO2 -> PbO + 0.5 O2 at 250 C in O2 gives dG_eff = +4.39 kJ/mol (+2.195 kJ/mol-atom = +0.505 RT), which receives negative soft penalty phi_thermo = -0.1006 but intentionally sits below the +2.0 RT DFT/JANAF uncertainty hard block. Additionally, T42's detector only counted phi_thermo < 0 when accepted=False.
- **`T42_MISS_4_K2Mg_NH2_4_Air_280C`**: Genuine planner blind spot (no threshold tuned): fixed-valence cation predominance checks K(+1) and Mg(+2) valences, not N(-3) amide oxidation/hydrolysis in humid air, and the bulk non-oxide air hard-block triggers only at T >= 500 C (280 C < 500 C).
- **`T42_MISS_5_KMgH3N2_Air_280C`**: Genuine planner blind spot (no threshold tuned): KH (hydride) + Mg(H2N)2 (amide) react violently with O2/H2O in air below 500 C, but K(+1)/Mg(+2) valences satisfy fixed-cation redox checks and T=280 C lies below the 500 C non-oxide air guard.

## 2. End-to-End Demonstrations: Gas-Byproduct Plausibility & Unresolved Requirements

### `DEMO_1_BaTiO3_Bulk_Powder` (`RECOMMENDED`)
- **Balanced equation**: `BaCO3 + TiO2 -> BaTiO3 + CO2` (`dG_eff = -61.4 kJ/mol`)
- **Gas byproducts**: Balancer=`['CO2']`; Decomposition heuristic=`['CO2']`
- **Plausibility**: Fully plausible: BaCO3 + TiO2 -> BaTiO3 + CO2(g) cleanly models calcination CO2 evolution above ~950 C, agreeing across both the reaction balancer (CO2) and decomposition heuristic (CO2).
- **Remaining unresolved requirements**:
  - executable_protocol_verified=False: lacks heating/cooling ramp rates, crucible material specification, powder particle-size distribution, and purge flow rate.
  - gpc_calibrated=False (not applicable to bulk powder).
  - No direct XRD/phase-purity experimental confirmation in-loop.

### `DEMO_2_LiFePO4_Inert_Olivine` (`RECOMMENDED`)
- **Balanced equation**: `FeH4(CO3)2 + 0.5 Li2CO3 + PH6NO4 -> LiFePO4 + 1.5 CO2 + 3.5 H2O + NH3 + CO` (`dG_eff = -587.44 kJ/mol`)
- **Gas byproducts**: Balancer=`['CO2', 'H2O', 'NH3', 'CO']`; Decomposition heuristic=`['NO2', 'O2', 'CO2']`
- **Plausibility**: Reaction balancer is chemically realistic for carbothermal/oxalate LiFePO4 inert firing: FeC2O4·2H2O + 0.5 Li2CO3 + NH4H2PO4 -> LiFePO4 + 1.5 CO2 + CO + NH3 + 3.5 H2O, properly retaining Fe2+ under inert atmosphere while co-evolving reducing CO alongside CO2/H2O/NH3. However, a discrepancy exists with the separate decomposition-staging heuristic, which string-matched 'NO4' inside PH6NO4 (NH4H2PO4) as if it were a nitrate and listed ['NO2', 'O2', 'CO2'] instead of ['NH3', 'H2O', 'CO2', 'CO'] — oxidizing O2/NO2 is implausible for NH4H2PO4 thermal decomposition.
- **Remaining unresolved requirements**:
  - Reconcile empirical formula normalizations (`FeH4(CO3)2`, `PH6NO4`) and nitrate-substring decomposition heuristic (`NO4` -> `NO2+O2`) with canonical chemical moieties (`FeC2O4·2H2O`, `NH4H2PO4`).
  - Carbon-coating additive dosage / H2-Ar trace reducing control to prevent Fe3+ impurity formation is not parameterized.
  - executable_protocol_verified=False (ramp rates, dwell profile, intermediate milling duration unspecified).

### `DEMO_3_SrTiO3_PLD_Epitaxial_Film` (`CONDITIONAL_RECOMMENDATION`)
- **Balanced equation**: `SrO + Ti + O2 -> SrTiO3` (`dG_eff = -854.23 kJ/mol`)
- **Gas byproducts**: Balancer=`[]`; Decomposition heuristic=`None`
- **Plausibility**: Clean condensed-phase + reactive chamber oxygen uptake: SrO + Ti + O2(chamber) -> SrTiO3 with zero spurious organic or carbon byproducts (T01 fixed earlier organometallic Ti(NMe2)4 / Sr(H9O5)2 bleed-through into PLD).
- **Remaining unresolved requirements**:
  - OPEN_SYSTEM_FLUX_UNCONSTRAINED_CONDITIONAL: requires quantitative per-target cation ablation flux / laser-pulse-ratio calibration across the 2 separate cation targets (SrO + Ti) or substitution with a single sintered SrTiO3 ablation target (`flux_verified=False`).
  - gpc_calibrated=False & executable_protocol_verified=False: missing laser fluence (J/cm2), repetition rate (Hz), pulse count, and target-to-substrate distance calibration for thickness control.
  - High temperature conformal interval (992.3 C, q80 = +/-402.9 C) exhibits residual predictive spread and spans a -94.2 C Stage-1 calibration bias note.

### `DEMO_4_TiO2_Hydrothermal_OOD_Abstention` (`OUT_OF_DOMAIN_ABSTAINED`)
- **Balanced equation**: `None` (`dG_eff = None kJ/mol`)
- **Gas byproducts**: Balancer=`[]`; Decomposition heuristic=`None`
- **Plausibility**: N/A — appropriately abstained prior to route generation (OUT_OF_DOMAIN_ABSTAINED, Tier 4).
- **Remaining unresolved requirements**:
  - Aqueous hydrothermal solubility equilibria (pH, mineralizer ionic strength, autogenous steam pressure) are outside the dry solid-state / vapor-phase operating domain.
