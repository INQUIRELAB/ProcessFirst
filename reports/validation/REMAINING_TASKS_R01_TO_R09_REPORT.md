# Remaining Tasks (R01–R09) Final Verification Report

> Frozen implementation & physical resources: [phase1_frozen_manifest.json](phase1_frozen_manifest.json)

## R01 — Controlled 2 × 2 × 2 Factorial Ablation (`Stratified_N220` & `Temporal_Clean_N150`)

| Arm (`Cond × Rec × Rerank`) | N=220 Final Adm | N=220 Strict | N=220 Top-1 | Temp N=137 Final Adm | Temp N=137 Top-1 |
|---|---|---|---|---|---|
| `C0_R0_P0__Agn_NoRec_Rank1` | `0.7545` | `0.4909` | `0.7045` | `0.7737` | `0.5328` |
| `C0_R1_P0__Agn_Rec_Rank1` | `0.7727` | `0.5091` | `0.7227` | `0.7956` | `0.5401` |
| `C1_R0_P0__Cond_NoRec_Rank1` | `0.7545` | `0.4909` | `0.7000` | `0.7883` | `0.5474` |
| `C1_R1_P0__Cond_Rec_Rank1` | `0.7727` | `0.5091` | `0.7182` | `0.8102` | `0.5547` |
| `C0_R0_P1__Agn_NoRec_Rerank` | `0.9500` | `0.6318` | `0.5864` | `0.9197` | `0.5474` |
| `C0_R1_P1__Agn_Rec_Rerank` | `0.9591` | `0.6409` | `0.5955` | `0.9343` | `0.5547` |
| `C1_R0_P1__Cond_NoRec_Rerank` | `0.9500` | `0.6273` | `0.5773` | `0.9343` | `0.5182` |
| `C1_R1_P1__Cond_Rec_Rerank_ProcessFirst` | `0.9636` | `0.6409` | `0.5864` | `0.9489` | `0.5255` |

**Isolated Single-Factor Contrasts on `Stratified_N220` (Final Admissibility):**
- Conditioning alone (`C=1 vs C=0` at `R=0, P=0`): $\Delta = +0.0000$ ($p_{\text{holm}} = 1$)
- Conservation recovery alone (`R=1 vs R=0` at `C=1, P=0`): $\Delta = +0.0182$ ($p_{\text{holm}} = 1$)
- Physical reranking alone (`P=1 vs P=0` at `C=1, R=1`): $\Delta = +0.1909$ ($p_{\text{holm}} = 4.55e-12$)

## R02 — Final-Status-Based Admissibility & Paired Statistics
- Note: In `Stratified_N220`, `5` Tier-3 `EXPLORATORY_PROPOSAL_ONLY` routes were previously counted in raw flag admissibility (`0.9864`) and are now strictly excluded (`0.9636`).
- `D vs PF_Matched` (N=220 final adm): $\Delta = +0.5500$ (`95% CI [0.4864, 0.6136]`, $p_{\text{holm}} = 5.266e-36$).
- `D vs PF_Matched` (Dev-DOI-excluded Temporal N=150): $\Delta = +0.2701$ (`p_holm = 2.115e-08`).

## R03 — Full 1,951-Vocab Source Compatibility & K=32 Verification
- `1,951`-vocab chemistry classification: `{'decomposing_salt': 506, 'condensed_solid_or_metal': 1298, 'volatile_mo_or_hydride': 147}`; remaining `H+O` tokens compatible with Sputter/PLD = **`1`** (down from `291`).
- Unseen thin-film `K=32` suitability (`N=100`): **`100/100 (1.0000)`** (up from pre-R03 `83/100`). All `N=201` held-out thin films at `K=32`: **`173/201 (0.9886)`**.

## R04 — Pressure & Condition-Domain Enforcement
- Stage 1 pressure-envelope compliance: Sputter `135/144`, ALD `8/13`, PLD `31/31`.
- Stage 3 condition-domain verification probes: **`9/9`** passed.

## R05 — Duplicate-Reaction Sensitivity & Dev-DOI Exclusion
- Full `N=220` (`n=220`): `D=0.9636` vs `PF=0.4136`.
- Canonical-only (`is_canonical=True`, `n=210`): `D=0.9619` vs `PF=0.3905`.
- Strictly Reaction-Disjoint across all DOIs (`n=80`): `D=0.975` vs `PF=0.55` (`D vs A delta=+0.2750`).
- Overlapping dev-benchmark DOIs excluded from Temporal `N=150`: `8`; Clean `N=150` `D=0.9489` vs `PF=0.6788`.

## R06 — Published-Route Evaluation Breakdown
- `Stratified_N220` (`n=220`): `{'3_EXTRACTION_OR_DATABASE_ARTIFACTS': 46, '1_ACCEPTED_STRICT': 76, '4_ACTUAL_PHYSICAL_DISAGREEMENTS': 29, '2_MISSING_EXPERIMENTAL_INPUTS': 69}`
- `Temporal_Clean_N150` (`n=137`): `{'1_ACCEPTED_STRICT': 80, '4_ACTUAL_PHYSICAL_DISAGREEMENTS': 43, '3_EXTRACTION_OR_DATABASE_ARTIFACTS': 14}`
- `HeldOut_TF_All_201` (`n=175`): `{'2_MISSING_EXPERIMENTAL_INPUTS': 116, '1_ACCEPTED_STRICT': 20, '4_ACTUAL_PHYSICAL_DISAGREEMENTS': 31, '3_EXTRACTION_OR_DATABASE_ARTIFACTS': 8}`

## R07 — Reproducible Mixed-Stage Product-Form Audit (`Dataset A`, `N=19,488`)
- Raw keyword flags: thin-film+bulk mixed `4`, thin-film-without-bulk `185`.
- Seed-2026 stratified audit (`n=100` mixed-stage): `{'INCIDENTAL_KEYWORD_FALSE_POSITIVE': 2, 'VALID_BULK_TARGET_PREP_FOR_THIN_FILM_PAPER': 2}` -> keyword precision for confirmed thin-film mislabeling = **`0.00`**, valid bulk target-prep / incidental FP = **`1.00`**.

## R08 — Complete Frozen Physical Resource State
- SQLite `mp_cache.sqlite` (`5290` rows, `2157` found -> `2157` unified unique formulas) and materialized `hull_residual_distribution.json` (`n=229`, mean `-0.2039` eV/atom) are SHA-256 locked in [phase1_frozen_manifest.json](phase1_frozen_manifest.json).
