# Authoritative Final Results Ledger (F01–F05 / R01–R09 / Phases 1–7)

> Frozen code & physical resource manifest: [phase1_frozen_manifest.json](phase1_frozen_manifest.json)

## 1. Reconciled Core & Corpus Denominators

| Domain / Benchmark | Exact Denominator | Exclusions / Missingness Ledger | Reconciled Outcome |
|---|---|---|---|
| **Unified Dataset (`nomad_unified_processes`)** | `81,022` / `92,525` | `11,422` unparseable target formula; `81` reserved `Frozen_N30` matches | `train=64,724`, `val=8,374`, `test=7,924` |
| **Held-Out Test Split (`test_idx`)** | `7,924` | `7,723` bulk; `201` thin-film (`144` Sputter, `31` PLD, `13` PVD-other, `13` ALD) | Complete test coverage |
| **Thin-Film Source Compatibility (`K=32`)** | **`175` / `201` eligible** | `26` thin-film rows lack extracted precursors (`17` PLD, `9` PVD-other) | **`173/175 (0.9886)`**; `100/100` on `N=100` subset |
| **ALD Stage-1 Pressure Compliance** | **`9` / `13` resolved** | **`4` missing (`P=None`)** from Stage-1 `bulk_solid_state` misrouting (`CdTe`, `Li2CO3`, `CsI`, `CsPbI3`) | **`8/9 (0.8889)`** in `[1, 5e4]` mTorr (`8/13 = 0.6154` overall) |
| **Cleaned External Benchmark (`2021–2024`)** | **`N = 137`** (`G = 117` DOIs) | Replaces uncleaned `N=150`; removes train/val overlaps + all `348` dev DOIs | `D = 0.9489` vs `PF_Matched = 0.7372` (`+0.2117`) |
| **Stratified Multi-Process (`rng=77`)** | `N = 220` (`G = 218`, `G_HTEM = 119`) | `120` bulk + `100` thin-film; `5` Tier-3 exploratory excluded in `R02` | `D` combined adm `0.9636`, strict `0.6409`, Top-1 `0.5864` |
| **Natural Uniform (`rng=42`)** | `N = 220` (`G = 217`) | `218` bulk + `2` sputter | `D` combined adm `0.9909`, strict `0.9818`, Top-1 `0.5864` |
| **DFT Hull Residuals (`R08` Frozen)** | `n = 229` LOO (`2,157` MP pool) | Historical pre-expansion snapshot was `n = 198` (`MAE = 0.2122`) | Frozen `mean = -0.2039`, `MAE = 0.2094` eV/atom |

## 2. Temperature & Method-Specific Sub-Denominators

- **`Stratified_N220` Paired Temperature (`n = 185`)**: `220` total − `30` missing GT temperature = `190` − `5` Tier-3 PVD-other numeric abstentions = **`185`**.
- **`Natural_Uniform_N220` Conformal Temperature (`n = 186`)**: `220` total − `34` missing GT temperature = **`186`**.
- **`Cleaned_External_N137` Paired Temperature (`n = 102`)**: `137` total − `35` missing GT temperature = **`102`**.
- **AtomicLimits ALD Temperature**: `13` held-out test queries (with same-DOI masking: **`0/13`** curated resolved and **`13/13`** abstained; `2` queries that resolved pre-masking disappeared once shared DOIs were masked); full clean AtomicLimits pool `141`, strictly out-of-trainval pool `44`.
- **Frozen `N=30` Regression (`T41`)**: `30/30` balanced & accepted; protocol sub-denominators are `27` methods (`20/27`), `21` mixing (`17/21`), `9` calcination (`7/9`; binary `25/30`), `8` containment (`8/8`), `16` cooling (`13/16`).
- **Failure-Mode Holdout (`T42`) & Pos/Neg Suite (`T43`) & Invariance (`T44`)**: `105/110` (`0.9545`), **`16/16` pairs (`32/32` cases)**, **`0/864`** hard-gate flips.

## 3. F01–F04 Authoritative Summary

- **F01 (`R02` Final Taxonomy, 10k DOI Bootstrap & LOPO)**: `Stratified_N220` `D` vs `PF_Matched` combined adm $\Delta = +0.5591$ (`[0.4911, 0.6256]`), HTEM-collapsed pub $\Delta = +0.3680$ (`[0.2839, 0.4538]`); `Natural_Uniform_N220` $\Delta = +0.3136$; `Cleaned_External_N137` $\Delta = +0.2117$ (`[0.1319, 0.2955]`).
- **F02 (Fair 6-Method `K=32` Comparison)**: `ProcessFirst_D` outperforms `PF_Multimethod_Top1` (`+0.1591` to `+0.1818`, $p_{\text{holm}} \le 1.61 \times 10^{-5}$), and shows comparable observed performance with no statistically significant difference versus `PF_Multimethod_K32_Fair` (`0.9636` vs `0.9727` on `N=220`; `0.9909` vs `0.9909` on `Uniform`; `0.9489` vs `0.9562` on `N=137`; two-sided McNemar $p_{\text{holm}} = 1.0$; not an equivalence proof).
- **F03 (Published-Route Reported vs. Imputed Separation)**: Documented-condition disagreements (`4A`) vs. imputed-condition disagreements (`4B`) are `22` vs `7` (`Stratified_N220`), `2` vs `21` (`Cleaned_External_N137`, where `0/137` reported atmosphere and withholding imputed `'air'` cleared `17` false conflicts), and `31` vs `2` (`HeldOut_TF_All_201` on `175` eligible routes); unbalanceable/stoichiometry/chemisorption artifacts (`3_SUSPECTED_EXTRACTION_OR_DATABASE_ARTIFACTS`) are `48`, `34`, and `8`.
- **F04 (Dataset Mixed-Stage Automated Audit & Corpus Mapping)**: Automated rule-based evidentiary classes (`strong_tf_cue` / `weak_tf_cue` / `cooccurring_bulk_tf` / `target_prep_or_incidental`) in inspected samples: Dataset A `Mixed_Stage` `24/24` (`2/8/0/14`) and `TF_Without_Bulk` `100/165` (`28/50/1/21`); Dataset B (`conditions_forDOI` tuples only) `Mixed_Stage` `100/1341` (`38/9/33/20`) and `TF_Without_Bulk` `100/400` (`47/20/23/10`). Mapped to final usable `81,022` corpus: `A_Mixed=22`, `A_TF_Only=128`, `B_Mixed=1162`, `B_TF_Only=362`.
