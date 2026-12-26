# Dataset provenance

All artifacts were downloaded by `synthesis_planner/data/acquire.py` and `models/llm/download.py`
from the providers' official locations. SHA-256 checksums (and provider-supplied MD5 values, where published)
are recorded in `data/manifests/*.json`; a mismatch aborts acquisition. Nothing was synthesised,
hand-edited or substituted. Acquisition date: 2026-10-27.

| Key | Artifact | Source / DOI | Licence | Records / files | Integrity | Status |
|---|---|---|---|---|---|---|
| A | Kononova et al. 2019 text-mined solid-state recipes, v3 | 10.6084/m9.figshare.9722159.v3 | CC BY 4.0 | 19,488 reactions (`solid-state_dataset_2019-06-27_upd.json`, 91.4 MB) | MD5 verified against figshare; SHA-256 `4be37c9a…a5130ab0` | used |
| B | Lee et al. 2025 solid-state syntheses with impurity phases (LLM-extracted, gpt-4o-2024-05-13) | 10.6084/m9.figshare.30423274 | CC BY 4.0 | 80,806 reactions (`SS_rxns_80806.json.gz`) | MD5 verified; SHA-256 `59fb0608…95b039c0` | used |
| C | ULSA synthesis-action annotations (synthesis-action-retriever v2.0.0) | 10.5281/zenodo.6383380 | other-open (Zenodo declaration) | 1 archive (443 kB) | MD5 verified; SHA-256 `0c31acbe…a490070e` | acquired; not used by any validated component (see BLOCKERS_AND_LIMITATIONS.md) |
| D | Materials Project | api.materialsproject.org | MP terms of use | — | — | **BLOCKED**: `MP_API_KEY` is not set in the environment; no MP data was fetched or invented |
| E | NIST-JANAF Thermochemical Tables (SRD 13) | 10.18434/T42S31 | NIST SRD (cite Chase 1998) | 1,789 tables catalogued and downloaded, 0 failures | per-table parsing checks; quarantine list in code | used |
| F1 | MatBERT base cased (2M papers) | github.com/lbnlp/MatBERT (S3 share) | repository licence | config, vocab, weights (438 MB) | SHA-256 recorded (no provider checksum published) | used as a retrieval encoder candidate |
| F2 | MatBERT synthesis-paragraph classifier (2020-11-08) | github.com/CederGroupHub/MatBERT-synthesis-classifier | repository licence | 6 files; `training_args.bin` deliberately not downloaded (pickled object) | SHA-256 recorded | acquired; not validated (see BLOCKERS_AND_LIMITATIONS.md) |
| G | User's graph-conditioned precursor model | — | — | — | — | **BLOCKED**: not present in the workspace; `UserGraphModelAdapter` raises with the list of required artifacts |
| LLM | Qwen/Qwen3.5-9B | huggingface.co, revision `c2022362…5ba337b9a` | Apache-2.0 | 4 safetensors shards, 19.3 GB | SHA-256 of every shard equals the Hub LFS SHA-256 | used |

## Publication years
Chronological splits need publication years, which the datasets do not carry. Years were resolved
from DOI metadata (`data/publication_meta.py`): all 65,794 DOIs resolved, 0 unresolved, range 1947–2024.
OpenAlex was queried first; after its free daily budget was exhausted the remaining DOIs were resolved
through Crossref. Cached in `data/interim/doi_metadata.jsonl`.

## Normalisation and quality flags (`data/preprocess.py`)
Records are never silently dropped; problems are recorded as flags and filtered per task.
Current counts (`reports/dataset_quality.json`, 100,294 records = 19,488 A + 80,806 B):

| Flag | Records | Meaning |
|---|---|---|
| `target_unparseable` | 21,175 | null target in B (≈9.9k), variable stoichiometry (6,294), acronyms/placeholders, or an element with Z > 100 (acronyms such as "NDs", "Mt", "SDs") |
| `precursor_unparseable` | 3,129 | at least one precursor string is not a fixed-stoichiometry formula |
| `target_element_not_in_precursors` | 942 | a target element (other than O, C, H, N) is supplied by no precursor |
| `target_oxygen_nonstoichiometry_nominal` | 978 | trailing oxygen δ (e.g. `O7-δ`) replaced by the nominal content; flagged |
| `target_fractional_subscripts_converted` | 299 | `a/b` subscripts converted to decimals; flagged |
| `heating_T_outside_extraction_window` | 256 | max heating temperature outside the plausible extraction window |
| `heating_time_outside_extraction_window` | 78 | heating time outside the plausible window |

Duplicates: identical (DOI, target + precursor set) rows form duplicate groups (5,921 multi-record groups,
4,838 spanning A and B). One canonical row per group is kept (A preferred, because its conditions are
reaction-scoped); B's impurity annotation is merged onto the canonical row. 94,050 canonical rows,
31,512 unique canonical targets.

Dataset-A label coverage is the limiting factor for condition models: of 19,488 A reactions, 10,146 have a
parseable fixed-stoichiometry target and precursors. B's conditions are paper-level, not reaction-scoped,
so condition models are trained on A only.

Fields such as `target_mp_id` / `target_mp_eabovehull` are those distributed *inside dataset B*; they were
not fetched from the Materials Project API (blocked, see D).

## Leakage-aware splits (`data/splits.py`, `data/splits/split_report.json`)
73,947 canonical usable rows. In every protocol a DOI never spans splits and val/test rows whose exact
reaction (target + precursor set) occurs in train are removed and counted.

| Split | Definition | Train | Val | Test | Removed |
|---|---|---|---|---|---|
| `chrono` | val ≥ 2017, test ≥ 2019 (70th/80th year percentiles) | 48,142 | 5,482 | 11,770 | 8,553 reaction leakage |
| `chrono_A` | same rule on dataset A only: val ≥ 2014, test ≥ 2015 | 6,964 | 495 | 1,670 | 1,017 reaction leakage |
| `target` | held-out target compositions (hash-grouped) | 59,186 | 4,540 | 4,504 | 5,717 DOI overlap |
| `chemsys` | held-out chemical systems | 59,683 | 4,583 | 5,135 | 4,546 DOI overlap |
| `sulfide_ood` | every sulfide target in test | 63,629 | 4,877 | 2,174 | 3,267 DOI overlap |

`chrono_A` exists because dataset A ends in 2018: under the pooled `chrono` cutoffs an A-only expert has
zero test rows (observed and reported, then fixed by giving A its own cutoffs under the identical rule).

## Synthetic data
The SFT trajectories (`data/processed/trajectories/`) are labelled
`SYNTHETIC_TEACHER_POLICY_WITH_REAL_TOOL_OBSERVATIONS`: a rule-based teacher chooses actions, every
observation is produced by the real tools, queries use chrono-train targets only, and retrieval inside the
trajectories is restricted to evidence published up to the last chrono-training year (2016), so no
validation/test-era recipe can reach the fine-tuned planner.
