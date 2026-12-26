# F02 — Fair Multimethod Baseline Comparison

> Frozen reference manifest: [phase1_frozen_manifest.json](phase1_frozen_manifest.json)
> Fair Stage-2 `PrecursorToProcessPredictor` trained on exact same `train_idx`/`val_idx` (`n=64724/8374`), 1,951-vocab, `epochs=20`, `batch_size=512`, `hidden=384`.

## 1. Stage-Level 6-Method Accuracy on Full Held-Out `test_idx` (`N = 7924`)

- `ProcessFirst Stage 1` (target+form only): blind = `0.9399`, form-conditioned = `0.9912`, macro-F1 (form) = `0.5599`
- `PrecursorToProcess` (given GT precursors + target + form): blind = `0.9876`, form-conditioned = `0.9970`, macro-F1 (form) = `0.8520`

## 2. End-to-End Fair Comparison Across All Cohorts (`R02` Final Taxonomy)

| Cohort | Model | Budget `K` | Combined Adm | Strict (`REC`) | Top-1 Exact | Context Method Acc | Blind Method Acc |
|---|---|---|---|---|---|---|---|
| `Stratified_N220` (`N=220`) | `PF_Legacy_BulkMatched` | `1 (bulk-only)` | `0.4045` | `0.4045` | `0.6227` | `0.5455` | `0.5455` |
| `Stratified_N220` (`N=220`) | `PF_Multimethod_Top1` | `1` | `0.7818` | `0.5045` | `0.7227` | `0.9773` | `0.9500` |
| `Stratified_N220` (`N=220`) | `PF_Multimethod_K32_Fair` | `32 (reranked)` | `0.9727` | `0.6318` | `0.5909` | `0.9636` | `0.9227` |
| `Stratified_N220` (`N=220`) | `PF_SharedMethod_Agn_K32` | `32 (reranked)` | `0.9591` | `0.6409` | `0.5955` | `0.9409` | `0.8773` |
| `Stratified_N220` (`N=220`) | `ProcessFirst_D` | `32 (reranked)` | `0.9636` | `0.6409` | `0.5864` | `0.9409` | `0.8773` |
| `Natural_Uniform_N220` (`N=220`) | `PF_Legacy_BulkMatched` | `1 (bulk-only)` | `0.6773` | `0.6773` | `0.6409` | `0.9909` | `0.9909` |
| `Natural_Uniform_N220` (`N=220`) | `PF_Multimethod_Top1` | `1` | `0.8318` | `0.8227` | `0.6364` | `1.0000` | `0.9909` |
| `Natural_Uniform_N220` (`N=220`) | `PF_Multimethod_K32_Fair` | `32 (reranked)` | `0.9909` | `0.9818` | `0.5727` | `1.0000` | `0.9864` |
| `Natural_Uniform_N220` (`N=220`) | `PF_SharedMethod_Agn_K32` | `32 (reranked)` | `0.9909` | `0.9818` | `0.5864` | `1.0000` | `0.9545` |
| `Natural_Uniform_N220` (`N=220`) | `ProcessFirst_D` | `32 (reranked)` | `0.9909` | `0.9818` | `0.5864` | `1.0000` | `0.9545` |
| `Cleaned_External_N137` (`N=137`) | `PF_Legacy_BulkMatched` | `1 (bulk-only)` | `0.7372` | `0.7372` | `0.5328` | `1.0000` | `1.0000` |
| `Cleaned_External_N137` (`N=137`) | `PF_Multimethod_Top1` | `1` | `0.7737` | `0.7737` | `0.5401` | `1.0000` | `1.0000` |
| `Cleaned_External_N137` (`N=137`) | `PF_Multimethod_K32_Fair` | `32 (reranked)` | `0.9562` | `0.9562` | `0.5328` | `1.0000` | `1.0000` |
| `Cleaned_External_N137` (`N=137`) | `PF_SharedMethod_Agn_K32` | `32 (reranked)` | `0.9343` | `0.9343` | `0.5547` | `1.0000` | `0.9854` |
| `Cleaned_External_N137` (`N=137`) | `ProcessFirst_D` | `32 (reranked)` | `0.9489` | `0.9489` | `0.5255` | `1.0000` | `0.9854` |

## 3. Head-to-Head Paired Contrasts: `ProcessFirst_D` vs `PF_Multimethod_Top1` & `PF_Multimethod_K32_Fair`

| Cohort | Metric | Baseline | ProcessFirst D | Base | Δ (95% DOI CI) | McNemar $p_{\text{holm}}$ |
|---|---|---|---|---|---|---|
| `Stratified_N220` | `combined_admissibility` | `D_vs_PF_Multimethod_Top1` | `0.9636` | `0.7818` | `+0.1818` `[0.1233, 0.2398]` | `2.422e-08` |
| `Stratified_N220` | `combined_admissibility` | `D_vs_PF_Multimethod_K32_Fair` | `0.9636` | `0.9727` | `-0.0091` `[-0.0357, 0.0138]` | `1.000e+00` |
| `Stratified_N220` | `strict_recommendation` | `D_vs_PF_Multimethod_Top1` | `0.6409` | `0.5045` | `+0.1364` `[0.0913, 0.1855]` | `2.794e-08` |
| `Stratified_N220` | `strict_recommendation` | `D_vs_PF_Multimethod_K32_Fair` | `0.6409` | `0.6318` | `+0.0091` `[0.0, 0.0228]` | `1.000e+00` |
| `Stratified_N220` | `precursor_top1_exact` | `D_vs_PF_Multimethod_Top1` | `0.5864` | `0.7227` | `-0.1364` `[-0.1918, -0.0818]` | `3.960e-05` |
| `Stratified_N220` | `precursor_top1_exact` | `D_vs_PF_Multimethod_K32_Fair` | `0.5864` | `0.5909` | `-0.0045` `[-0.0364, 0.0274]` | `1.000e+00` |
| `Stratified_N220` | `context_method_accuracy` | `D_vs_PF_Multimethod_Top1` | `0.9409` | `0.9773` | `-0.0364` `[-0.0633, -0.0136]` | `9.375e-02` |
| `Stratified_N220` | `context_method_accuracy` | `D_vs_PF_Multimethod_K32_Fair` | `0.9409` | `0.9636` | `-0.0227` `[-0.0459, 0.0]` | `1.000e+00` |
| `Stratified_N220` | `blind_method_accuracy` | `D_vs_PF_Multimethod_Top1` | `0.8773` | `0.9500` | `-0.0727` `[-0.1142, -0.032]` | `1.112e-02` |
| `Stratified_N220` | `blind_method_accuracy` | `D_vs_PF_Multimethod_K32_Fair` | `0.8773` | `0.9227` | `-0.0455` `[-0.0872, -0.0045]` | `5.773e-01` |
| `Natural_Uniform_N220` | `combined_admissibility` | `D_vs_PF_Multimethod_Top1` | `0.9909` | `0.8318` | `+0.1591` `[0.1136, 0.2072]` | `1.048e-09` |
| `Natural_Uniform_N220` | `combined_admissibility` | `D_vs_PF_Multimethod_K32_Fair` | `0.9909` | `0.9909` | `+0.0000` `[-0.0136, 0.0136]` | `1.000e+00` |
| `Natural_Uniform_N220` | `strict_recommendation` | `D_vs_PF_Multimethod_Top1` | `0.9818` | `0.8227` | `+0.1591` `[0.1136, 0.2072]` | `1.048e-09` |
| `Natural_Uniform_N220` | `strict_recommendation` | `D_vs_PF_Multimethod_K32_Fair` | `0.9818` | `0.9818` | `+0.0000` `[-0.0136, 0.0136]` | `1.000e+00` |
| `Natural_Uniform_N220` | `precursor_top1_exact` | `D_vs_PF_Multimethod_Top1` | `0.5864` | `0.6364` | `-0.0500` `[-0.0968, -0.0045]` | `7.986e-01` |
| `Natural_Uniform_N220` | `precursor_top1_exact` | `D_vs_PF_Multimethod_K32_Fair` | `0.5864` | `0.5727` | `+0.0136` `[-0.0226, 0.0502]` | `1.000e+00` |
| `Natural_Uniform_N220` | `context_method_accuracy` | `D_vs_PF_Multimethod_Top1` | `1.0000` | `1.0000` | `+0.0000` `[0.0, 0.0]` | `1.000e+00` |
| `Natural_Uniform_N220` | `context_method_accuracy` | `D_vs_PF_Multimethod_K32_Fair` | `1.0000` | `1.0000` | `+0.0000` `[0.0, 0.0]` | `1.000e+00` |
| `Natural_Uniform_N220` | `blind_method_accuracy` | `D_vs_PF_Multimethod_Top1` | `0.9545` | `0.9909` | `-0.0364` `[-0.0646, -0.0091]` | `3.438e-01` |
| `Natural_Uniform_N220` | `blind_method_accuracy` | `D_vs_PF_Multimethod_K32_Fair` | `0.9545` | `0.9864` | `-0.0318` `[-0.0642, 0.0]` | `1.000e+00` |
| `Cleaned_External_N137` | `combined_admissibility` | `D_vs_PF_Multimethod_Top1` | `0.9489` | `0.7737` | `+0.1752` `[0.1079, 0.2463]` | `1.609e-05` |
| `Cleaned_External_N137` | `combined_admissibility` | `D_vs_PF_Multimethod_K32_Fair` | `0.9489` | `0.9562` | `-0.0073` `[-0.0451, 0.0296]` | `1.000e+00` |
| `Cleaned_External_N137` | `strict_recommendation` | `D_vs_PF_Multimethod_Top1` | `0.9489` | `0.7737` | `+0.1752` `[0.1079, 0.2463]` | `1.609e-05` |
| `Cleaned_External_N137` | `strict_recommendation` | `D_vs_PF_Multimethod_K32_Fair` | `0.9489` | `0.9562` | `-0.0073` `[-0.0451, 0.0296]` | `1.000e+00` |
| `Cleaned_External_N137` | `precursor_top1_exact` | `D_vs_PF_Multimethod_Top1` | `0.5255` | `0.5401` | `-0.0146` `[-0.0606, 0.0296]` | `1.000e+00` |
| `Cleaned_External_N137` | `precursor_top1_exact` | `D_vs_PF_Multimethod_K32_Fair` | `0.5255` | `0.5328` | `-0.0073` `[-0.0448, 0.0301]` | `1.000e+00` |
| `Cleaned_External_N137` | `context_method_accuracy` | `D_vs_PF_Multimethod_Top1` | `1.0000` | `1.0000` | `+0.0000` `[0.0, 0.0]` | `1.000e+00` |
| `Cleaned_External_N137` | `context_method_accuracy` | `D_vs_PF_Multimethod_K32_Fair` | `1.0000` | `1.0000` | `+0.0000` `[0.0, 0.0]` | `1.000e+00` |
| `Cleaned_External_N137` | `blind_method_accuracy` | `D_vs_PF_Multimethod_Top1` | `0.9854` | `1.0000` | `-0.0146` `[-0.0382, 0.0]` | `1.000e+00` |
| `Cleaned_External_N137` | `blind_method_accuracy` | `D_vs_PF_Multimethod_K32_Fair` | `0.9854` | `1.0000` | `-0.0146` `[-0.0382, 0.0]` | `1.000e+00` |

> **Statistical Interpretation Note:** Under two-sided paired McNemar tests against `PF_Multimethod_K32_Fair`, `ProcessFirst_D` exhibits comparable observed performance with no statistically significant difference ($p_{\text{holm}} = 1.000$ across all cohorts; failing to reject equality is not a statistical equivalence/TOST proof).
