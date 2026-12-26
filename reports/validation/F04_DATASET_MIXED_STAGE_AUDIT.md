# F04 — Dataset A & Dataset B Mixed-Stage Audit & Final Corpus Mapping

> Deterministic seed: `2026`. **Evidentiary caveat:** all classifications below come from automated regex heuristics (`_classify_text`) over paragraph text (`Dataset A`) or `conditions_forDOI` tuples (`Dataset B`), and are labeled by automated evidentiary strength without manual full-paper verification or prevalence extrapolation.

## 1. Detection Totals (Identical Regex Procedure)

| Dataset | Total Records | Text Source | Any TF Mention | Mixed-Stage (`TF & Bulk`) | TF Without Bulk KW |
|---|---|---|---|---|---|
| `Dataset A` | `19488` | `records.parquet::paragraph` | `189` | `24` | `165` |
| `Dataset B` | `80806` | `SS_rxns_80806.json.gz::conditions_forDOI` | `1741` | `1341` | `400` |

## 2. Automated Evidentiary-Strength Classifications (`n = min(100, total_flagged)`)

| Cohort | Total Flagged | Audited `n` (`mode`) | `1_STRONG_AUTOMATED_THIN_FILM_CUE` | `2_WEAK_OR_PARTIAL_THIN_FILM_CUE` | `3_COOCCURRING_BULK_AND_THIN_FILM_CUES` | `4_PROBABLE_TARGET_PREP_OR_INCIDENTAL_MENTION` |
|---|---|---|---|---|---|---|
| `Dataset_A_Mixed_Stage` | `24` | `24` (`census_all_flagged (<100)`) | `2` | `8` | `0` | `14` |
| `Dataset_A_ThinFilm_Without_BulkOps` | `165` | `100` (`random_sample_n100_seed_2026`) | `28` | `50` | `1` | `21` |
| `Dataset_B_Mixed_Stage` | `1341` | `100` (`random_sample_n100_seed_2026`) | `38` | `9` | `33` | `20` |
| `Dataset_B_ThinFilm_Without_BulkOps` | `400` | `100` (`random_sample_n100_seed_2026`) | `47` | `20` | `23` | `10` |

## 3. Mapping of Flagged Records to Final Modeling Corpus (`81,022` Usable: `train=64,724`, `val=8,374`, `test=7,924`)

| Cohort | Raw Flagged | Not in NOMAD | Excluded Pre-Split | Mapped in `81,022` (records) | `train` / `val` / `test` | `method_family` (`product_form`) | `Strat_N220` / `Nat_N220` |
|---|---|---|---|---|---|---|---|
| `Dataset_A_Mixed_Stage` | `24` | `0` | `2` | `22` (`22`) | `18` / `3` / `1` | `{'bulk_solid_state': 22}` (`{'bulk_powder': 22}`) | `0` / `0` |
| `Dataset_A_ThinFilm_Without_BulkOps` | `165` | `0` | `38` | `127` (`128`) | `104` / `13` / `11` | `{'bulk_solid_state': 127, 'pulsed_laser_deposition': 1}` (`{'bulk_powder': 127, 'thin_film': 1}`) | `0` / `1` |
| `Dataset_B_Mixed_Stage` | `1341` | `130` | `49` | `1162` (`1162`) | `941` / `113` / `108` | `{'bulk_solid_state': 1162}` (`{'bulk_powder': 1162}`) | `1` / `2` |
| `Dataset_B_ThinFilm_Without_BulkOps` | `400` | `29` | `9` | `362` (`362`) | `293` / `35` / `34` | `{'bulk_solid_state': 362}` (`{'bulk_powder': 362}`) | `1` / `1` |
