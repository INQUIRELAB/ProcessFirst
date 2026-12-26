# F03 — Published-Route Diagnostic Audit (Reported vs. Imputed Conditions)

> Frozen reference manifest: [phase1_frozen_manifest.json](phase1_frozen_manifest.json)

## 1. Condition Reporting vs. Imputation Provenance

| Cohort (`N`) | Temp Reported | Duration Reported | Atmosphere Reported | Pressure Reported | Substrate Reported |
|---|---|---|---|---|---|
| `Stratified_N220` (`220`) | `190/220` (`86.4%`) | `169/220` (`76.8%`) | `107/220` (`48.6%`) | `11/220` (`5.0%`) | `76/220` (`34.5%`) |
| `Cleaned_External_N137` (`137`) | `102/137` (`74.5%`) | `76/137` (`55.5%`) | `0/137` (`0.0%`) | `0/137` (`0.0%`) | `0/137` (`0.0%`) |
| `HeldOut_TF_All_201` (`175`) | `169/175` (`96.6%`) | `150/175` (`85.7%`) | `175/175` (`100.0%`) | `14/175` (`8.0%`) | `108/175` (`61.7%`) |

## 2. Recalculated Diagnostic Category Counts (Documented vs. Imputed Disagreements & Suspected Extraction Artifacts)

| Cohort (`N`) | `1_ACCEPTED_STRICT` | `2_MISSING_EXPERIMENTAL_INPUTS` | `3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS` | `4A_PHYS_DISAGREEMENT_DOCUMENTED` | `4B_PHYS_DISAGREEMENT_IMPUTED` |
|---|---|---|---|---|---|
| `Stratified_N220` (`220`) | `76` (`34.5%`) | `67` (`30.5%`) | `48` (`21.8%`) | `22` (`10.0%`) | `7` (`3.2%`) |
| `Cleaned_External_N137` (`137`) | `80` (`58.4%`) | `0` (`0.0%`) | `34` (`24.8%`) | `2` (`1.5%`) | `21` (`15.3%`) |
| `HeldOut_TF_All_201` (`175`) | `20` (`11.4%`) | `114` (`65.1%`) | `8` (`4.6%`) | `31` (`17.7%`) | `2` (`1.1%`) |

## 3. Root Causes Separating Documented vs. Imputed Disagreements
- **`Stratified_N220`**: Documented `{'THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG': 19, 'SUBSTRATE_THERMAL_BUDGET_EXCEEDED': 2, 'SUB_TAMMANN_DIFFUSION_INFEASIBLE': 1}`; Imputed `{'THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG': 6, 'SUB_TAMMANN_DIFFUSION_INFEASIBLE': 1}`; Counterfactual withholding of imputed `'air'` atm cleared `0` false conflicts.
- **`Cleaned_External_N137`**: Documented `{'SUB_TAMMANN_DIFFUSION_INFEASIBLE': 2}`; Imputed `{'ATMOSPHERE_REDOX_CONFLICT': 20, 'THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG': 4, 'SUB_TAMMANN_DIFFUSION_INFEASIBLE': 3}`; Counterfactual withholding of imputed `'air'` atm cleared `17` false conflicts.
- **`HeldOut_TF_All_201`**: Documented `{'THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG': 28, 'SUBSTRATE_THERMAL_BUDGET_EXCEEDED': 2, 'INCOMPATIBLE_NON_VOLATILE_SOLID_FOR_ALD': 1}`; Imputed `{'THERMODYNAMICALLY_UNFAVORABLE_POSITIVE_DG': 2}`; Counterfactual withholding of imputed `'air'` atm cleared `0` false conflicts.
