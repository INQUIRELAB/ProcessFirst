# F01 — Final Publication-Level Statistical Analysis

> Frozen build & resources: [phase1_frozen_manifest.json](phase1_frozen_manifest.json)
> Bootstrap resamples: `10000` (`seed=42`); final `R02` taxonomy excludes Tier-3 `EXPLORATORY_PROPOSAL_ONLY` from `combined_admissibility` and `strict_recommendation`.

## 1. Per-Cohort Endpoint Summary (`ProcessFirst D` vs Key Comparators)

| Cohort (`N`, Clusters `G`) | Arm | Precursor Top-1 | Strict (`RECOMMENDED`) | Combined Adm (`REC \| COND`) | Tier-3 Excl. |
|---|---|---|---|---|---|
| `Stratified_N220_GranularDOI` (`N=220`, `G=218`) | `PF_Matched` | `0.6227` | `0.4045` | `0.4045` | `0` |
| `Stratified_N220_GranularDOI` (`N=220`, `G=218`) | `A_Agn_NoRec_Rank1` | `0.7045` | `0.4909` | `0.7545` | `4` |
| `Stratified_N220_GranularDOI` (`N=220`, `G=218`) | `C_Cond_Rec_Rank1` | `0.7182` | `0.5091` | `0.7727` | `4` |
| `Stratified_N220_GranularDOI` (`N=220`, `G=218`) | `B_Agn_Rec_Rerank` | `0.5955` | `0.6409` | `0.9591` | `5` |
| `Stratified_N220_GranularDOI` (`N=220`, `G=218`) | `D_ProcessFirst` | `0.5864` | `0.6409` | `0.9636` | `5` |
| `Natural_Uniform_N220` (`N=220`, `G=217`) | `PF_Matched` | `0.6409` | `0.6773` | `0.6773` | `0` |
| `Natural_Uniform_N220` (`N=220`, `G=217`) | `A_Agn_NoRec_Rank1` | `0.6136` | `0.8000` | `0.8091` | `0` |
| `Natural_Uniform_N220` (`N=220`, `G=217`) | `C_Cond_Rec_Rank1` | `0.6500` | `0.8364` | `0.8455` | `0` |
| `Natural_Uniform_N220` (`N=220`, `G=217`) | `B_Agn_Rec_Rerank` | `0.5864` | `0.9818` | `0.9909` | `0` |
| `Natural_Uniform_N220` (`N=220`, `G=217`) | `D_ProcessFirst` | `0.5864` | `0.9818` | `0.9909` | `0` |
| `Cleaned_External_N137` (`N=137`, `G=117`) | `PF_Matched` | `0.5328` | `0.7372` | `0.7372` | `0` |
| `Cleaned_External_N137` (`N=137`, `G=117`) | `A_Agn_NoRec_Rank1` | `0.5328` | `0.7737` | `0.7737` | `0` |
| `Cleaned_External_N137` (`N=137`, `G=117`) | `C_Cond_Rec_Rank1` | `0.5547` | `0.8102` | `0.8102` | `0` |
| `Cleaned_External_N137` (`N=137`, `G=117`) | `B_Agn_Rec_Rerank` | `0.5547` | `0.9343` | `0.9343` | `0` |
| `Cleaned_External_N137` (`N=137`, `G=117`) | `D_ProcessFirst` | `0.5255` | `0.9489` | `0.9489` | `0` |

## 2. Separate Paired Comparisons (`ProcessFirst D` minus `PrecursorFirst_Matched` & `Arm A`): Record-Weighted, Publication-Weighted, 10,000-Resample DOI-Clustered Bootstrap CIs, & LOPO Ranges

| Cohort | Metric | Contrast | Rec Δ (95% DOI Boot CI) | Pub Δ (95% DOI Boot CI) | LOPO Rec `[min, med, max]` | LOPO Pub `[min, max]` | McNemar $p_{\text{holm}}$ | Cluster Wilcoxon $p$ |
|---|---|---|---|---|---|---|---|---|
| `cohort_A1_Stratified_N220_granular_DOI` | `combined_admissibility` | `D_vs_PF_Matched` | `+0.5591` `[0.4911, 0.6256]` | `+0.5596` `[0.4954, 0.6239]` | `[+0.5550, +0.5571, +0.5642]` | `[+0.5576, +0.5622]` | `3.009e-36` | `2.308e-28` |
| `cohort_A1_Stratified_N220_granular_DOI` | `combined_admissibility` | `D_vs_A_Agn_NoRec_Rank1` | `+0.2091` `[0.1553, 0.2646]` | `+0.2064` `[0.156, 0.2615]` | `[+0.2018, +0.2100, +0.2110]` | `[+0.2028, +0.2074]` | `3.979e-13` | `1.970e-11` |
| `cohort_A1_Stratified_N220_granular_DOI` | `strict_recommendation` | `D_vs_PF_Matched` | `+0.2364` `[0.1644, 0.3091]` | `+0.2339` `[0.1606, 0.3073]` | `[+0.2294, +0.2374, +0.2420]` | `[+0.2304, +0.2396]` | `9.021e-09` | `3.886e-09` |
| `cohort_A1_Stratified_N220_granular_DOI` | `strict_recommendation` | `D_vs_A_Agn_NoRec_Rank1` | `+0.1500` `[0.1041, 0.2]` | `+0.1468` `[0.1009, 0.1972]` | `[+0.1422, +0.1507, +0.1514]` | `[+0.1429, +0.1475]` | `2.561e-09` | `1.542e-08` |
| `cohort_A1_Stratified_N220_granular_DOI` | `precursor_top1_exact` | `D_vs_PF_Matched` | `-0.0364` `[-0.1045, 0.0318]` | `-0.0367` `[-0.1055, 0.0321]` | `[-0.0411, -0.0365, -0.0320]` | `[-0.0415, -0.0323]` | `1.000e+00` | `2.935e-01` |
| `cohort_A1_Stratified_N220_granular_DOI` | `precursor_top1_exact` | `D_vs_A_Agn_NoRec_Rank1` | `-0.1182` `[-0.1757, -0.0594]` | `-0.1193` `[-0.1789, -0.0596]` | `[-0.1233, -0.1187, -0.1142]` | `[-0.1244, -0.1152]` | `5.302e-04` | `8.868e-05` |
| `cohort_A2_Stratified_N220_HTEM_Facility_Collapsed` | `combined_admissibility` | `D_vs_PF_Matched` | `+0.5591` `[0.3025, 0.6834]` | `+0.3680` `[0.2839, 0.4538]` | `[+0.3667, +0.5616, +0.5642]` | `[+0.3626, +0.3711]` | `3.009e-36` | `5.241e-11` |
| `cohort_A2_Stratified_N220_HTEM_Facility_Collapsed` | `combined_admissibility` | `D_vs_A_Agn_NoRec_Rank1` | `+0.2091` `[0.1653, 0.2927]` | `+0.2284` `[0.1543, 0.304]` | `[+0.2018, +0.2100, +0.2333]` | `[+0.2219, +0.2303]` | `3.979e-13` | `1.903e-07` |
| `cohort_A2_Stratified_N220_HTEM_Facility_Collapsed` | `strict_recommendation` | `D_vs_PF_Matched` | `+0.2364` `[0.1483, 0.4344]` | `+0.3620` `[0.278, 0.4538]` | `[+0.2294, +0.2374, +0.3667]` | `[+0.3566, +0.3651]` | `9.021e-09` | `5.241e-11` |
| `cohort_A2_Stratified_N220_HTEM_Facility_Collapsed` | `strict_recommendation` | `D_vs_A_Agn_NoRec_Rank1` | `+0.1500` `[0.0909, 0.2927]` | `+0.2273` `[0.1521, 0.3029]` | `[+0.1422, +0.1507, +0.2333]` | `[+0.2208, +0.2292]` | `2.561e-09` | `1.903e-07` |
| `cohort_A2_Stratified_N220_HTEM_Facility_Collapsed` | `precursor_top1_exact` | `D_vs_PF_Matched` | `-0.0364` `[-0.122, 0.0019]` | `-0.0672` `[-0.1429, 0.0084]` | `[-0.0667, -0.0365, -0.0320]` | `[-0.0763, -0.0593]` | `1.000e+00` | `7.364e-02` |
| `cohort_A2_Stratified_N220_HTEM_Facility_Collapsed` | `precursor_top1_exact` | `D_vs_A_Agn_NoRec_Rank1` | `-0.1182` `[-0.1609, -0.0248]` | `-0.0854` `[-0.1637, -0.0027]` | `[-0.1233, -0.1187, -0.0833]` | `[-0.0946, -0.0776]` | `5.302e-04` | `3.977e-02` |
| `cohort_C_Natural_Uniform_N220_DOI` | `combined_admissibility` | `D_vs_PF_Matched` | `+0.3136` `[0.25, 0.3784]` | `+0.3134` `[0.2488, 0.3779]` | `[+0.3073, +0.3151, +0.3196]` | `[+0.3102, +0.3194]` | `9.758e-19` | `4.380e-16` |
| `cohort_C_Natural_Uniform_N220_DOI` | `combined_admissibility` | `D_vs_A_Agn_NoRec_Rank1` | `+0.1818` `[0.1324, 0.2342]` | `+0.1820` `[0.1336, 0.235]` | `[+0.1781, +0.1826, +0.1835]` | `[+0.1782, +0.1829]` | `2.547e-11` | `4.041e-10` |
| `cohort_C_Natural_Uniform_N220_DOI` | `strict_recommendation` | `D_vs_PF_Matched` | `+0.3045` `[0.242, 0.3687]` | `+0.3041` `[0.2442, 0.3687]` | `[+0.2982, +0.3059, +0.3105]` | `[+0.3009, +0.3102]` | `3.558e-18` | `1.208e-15` |
| `cohort_C_Natural_Uniform_N220_DOI` | `strict_recommendation` | `D_vs_A_Agn_NoRec_Rank1` | `+0.1818` `[0.1324, 0.2342]` | `+0.1820` `[0.1336, 0.235]` | `[+0.1781, +0.1826, +0.1835]` | `[+0.1782, +0.1829]` | `2.547e-11` | `4.041e-10` |
| `cohort_C_Natural_Uniform_N220_DOI` | `precursor_top1_exact` | `D_vs_PF_Matched` | `-0.0545` `[-0.1, -0.0092]` | `-0.0530` `[-0.0968, -0.0092]` | `[-0.0594, -0.0548, -0.0502]` | `[-0.0579, -0.0486]` | `2.027e-01` | `2.682e-02` |
| `cohort_C_Natural_Uniform_N220_DOI` | `precursor_top1_exact` | `D_vs_A_Agn_NoRec_Rank1` | `-0.0273` `[-0.078, 0.0229]` | `-0.0253` `[-0.0761, 0.0276]` | `[-0.0320, -0.0274, -0.0228]` | `[-0.0301, -0.0208]` | `1.000e+00` | `3.788e-01` |
| `cohort_B_Cleaned_External_N137_DOI` | `combined_admissibility` | `D_vs_PF_Matched` | `+0.2117` `[0.1319, 0.2955]` | `+0.2265` `[0.1409, 0.3162]` | `[+0.2000, +0.2132, +0.2206]` | `[+0.2198, +0.2371]` | `1.193e-05` | `1.072e-05` |
| `cohort_B_Cleaned_External_N137_DOI` | `combined_admissibility` | `D_vs_A_Agn_NoRec_Rank1` | `+0.1752` `[0.1111, 0.2443]` | `+0.1880` `[0.1197, 0.2607]` | `[+0.1630, +0.1765, +0.1805]` | `[+0.1810, +0.1897]` | `1.788e-06` | `3.657e-06` |
| `cohort_B_Cleaned_External_N137_DOI` | `strict_recommendation` | `D_vs_PF_Matched` | `+0.2117` `[0.1319, 0.2955]` | `+0.2265` `[0.1409, 0.3162]` | `[+0.2000, +0.2132, +0.2206]` | `[+0.2198, +0.2371]` | `1.193e-05` | `1.072e-05` |
| `cohort_B_Cleaned_External_N137_DOI` | `strict_recommendation` | `D_vs_A_Agn_NoRec_Rank1` | `+0.1752` `[0.1111, 0.2443]` | `+0.1880` `[0.1197, 0.2607]` | `[+0.1630, +0.1765, +0.1805]` | `[+0.1810, +0.1897]` | `1.788e-06` | `3.657e-06` |
| `cohort_B_Cleaned_External_N137_DOI` | `precursor_top1_exact` | `D_vs_PF_Matched` | `-0.0073` `[-0.0552, 0.039]` | `-0.0128` `[-0.0641, 0.0385]` | `[-0.0148, -0.0074, +0.0000]` | `[-0.0216, -0.0043]` | `1.000e+00` | `5.453e-01` |
| `cohort_B_Cleaned_External_N137_DOI` | `precursor_top1_exact` | `D_vs_A_Agn_NoRec_Rank1` | `-0.0073` `[-0.0547, 0.0394]` | `-0.0128` `[-0.0684, 0.0385]` | `[-0.0148, -0.0074, +0.0000]` | `[-0.0216, -0.0043]` | `1.000e+00` | `5.598e-01` |
