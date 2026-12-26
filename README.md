# Process-First Inorganic Synthesis Planner

Research framework for physics-informed, process-conditioned inorganic synthesis route planning across bulk solid-state and thin-film deposition methods (`bulk_solid_state`, `sputter_deposition`, `pulsed_laser_deposition`, `atomic_layer_deposition`, `molecular_beam_epitaxy`, `physical_vapor_deposition_other`).

> **Scope & Output Semantics:** All outputs are **physically screened synthesis route proposals** for domain-expert review (`executable_protocol_verified = false`, `gpc_calibrated = false`). Out-of-domain wet-chemical, hydrothermal, solvothermal, molten-flux, and chemical vapor transport requests trigger deterministic `OUT_OF_DOMAIN_ABSTAINED` responses.

---

## Architecture Overview

1. **Stage 1 — `ProcessProtocolPredictor`** (`synthesis_planner/models/process/process_predictor.py`): Predicts processing method family, primary temperature, pre-heating temperature, duration, chamber atmosphere, growth pressure, and synthesis operation flags conditioned on target composition and desired product form.
2. **Stage 2 — `ProcessPrecursorSelector`** (`synthesis_planner/models/process/process_precursor_selector.py`): Generates top-$K$ candidate precursor sets from a canonicalized `1,951`-entry precursor vocabulary conditioned on predicted or user-specified process parameters.
3. **Stage 3 — `build_process_physical_representation`** (`synthesis_planner/physics/process_representations.py`): Screens and reranks proposals using process-specific stoichiometric/open-system flux conservation, NIST-JANAF / NASA CEA / Materials Project DFT thermochemistry, predominance redox compatibility, Tammann/D4 diffusion kinetics, and split-conformal operating-domain calibration.

---

## Repository Structure

```
.
├── pyproject.toml                   # Package metadata & pytest config (Python >= 3.11)
├── requirements.txt                 # Direct dependencies
├── requirements.lock.txt            # Pinned environment snapshot
├── .env.example                     # Template for MP_API_KEY and cache paths
├── REPRODUCIBILITY.md               # Step-by-step end-to-end reproduction workflow
├── data/processed/physics_reference/
│   ├── hull_residual_distribution.json
│   └── physics_reference_metadata.json
├── synthesis_planner/               # Core Python package, CLI, physics engines, models, tests
├── scripts/                         # Data acquisition, model training, & validation runners
└── reports/validation/              # Reconciled evaluation ledgers (F01–F05, R01–R09, Phases 1–7)
```

*(Large binary model checkpoints, raw datasets, `.parquet` tables, `.sqlite` caches, and raw trace logs are intentionally omitted to keep the repository lightweight. Full acquisition and training instructions are below.)*

---

## Installation

All filesystem destinations default cleanly to relative folders under the repository root (configurable via `SYNPLAN_REPO`, `SYNPLAN_DATA`, `SYNPLAN_CHECKPOINTS`, and `HF_HOME`).

```bash
git clone <your-repo-url>
cd <repo-dir>

python -m venv .venv
source .venv/bin/activate          # On Windows PowerShell: .\.venv\Scripts\Activate.ps1

# Install PyTorch matching your CUDA toolkit first, e.g. CUDA 12.8:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.lock.txt
pip install -e . --no-deps

cp .env.example .env
# Edit .env and add your MP_API_KEY if querying Materials Project online.
```

---

## External Datasets & Model Downloads

No proprietary datasets or large pretrained model weights are bundled in this repository. Use the built-in acquisition pipeline (`synplan acquire` and `scripts/acquire_and_unify_nomad_data.py`) or download from the official upstream locations:

| Resource | Official Source / DOI | Purpose | Local Destination (`SYNPLAN_DATA` / Cache) |
|---|---|---|---|
| **Dataset A** (Kononova et al. 2019, 19,488 reactions) | [10.6084/m9.figshare.9722159.v3](https://doi.org/10.6084/m9.figshare.9722159.v3) | Solid-state literature recipes | `data/raw/A_kononova2019/` (via `synplan acquire A_kononova2019`) |
| **Dataset B** (Lee et al. 2025, 80,806 reactions) | [10.6084/m9.figshare.30423274](https://doi.org/10.6084/m9.figshare.30423274) | Solid-state reactions & impurity annotations | `data/raw/B_lee2025_impurity/` (via `synplan acquire B_lee2025_impurity`) |
| **Dataset C** (ULSA, optional) | [10.5281/zenodo.6383380](https://doi.org/10.5281/zenodo.6383380) | Annotated synthesis actions | `data/raw/C_ulsa_actions/` (via `synplan acquire C_ulsa_actions`) |
| **NIST-JANAF Tables** (SRD 13) | [janaf.nist.gov](https://janaf.nist.gov/) (`10.18434/T42S31`) | Finite-$T$ thermochemistry | `data/processed/physics_reference/janaf_*.parquet` |
| **NASA CEA Thermo** | [github.com/nasa/cea](https://github.com/nasa/cea) (`data/thermo.inp`) | Condensed & gas heat capacities / $\Delta G$ | `data/processed/physics_reference/nasa_cea_species.parquet` |
| **Materials Project DFT** | [materialsproject.org](https://materialsproject.org/) (`MP_API_KEY`) | 0 K $E_f$ & phase stability (`mp_cache.sqlite`) | `data/processed/physics_reference/` |
| **HTEM** (NREL/NLR) | [htem.nlr.gov](https://htem.nlr.gov/) / `htem-api.nlr.gov/api` | PLD & sputter libraries | `data/external/htem/` |
| **PARADIM** MBE | [data.paradim.org](https://data.paradim.org/) / `girder.portal.data.paradim.org/api/v1` | MBE growth logs & recipes | `data/external/paradim/` |
| **AtomicLimits ALD / AWASES** | [atomiclimits.com/alddatabase](https://www.atomiclimits.com/alddatabase/) & [awases-ald](https://github.com/jd-coderepos/awases-ald) | ALD recipes & temperature windows | `data/external/ald/` |
| **PLD-BERT / ORNL-DataMatls** | [github.com/ORNL-DataMatls](https://github.com/ORNL-DataMatls) & [10.6084/m9.figshare.24770916](https://doi.org/10.6084/m9.figshare.24770916) | Literature PLD extraction (`PLD-Oxides`) | `data/external/pld_bert/` |
| **2DCC LiST / GR-ResQ** *(optional)* | [PSU 2DCC](https://www.mip.psu.edu/2d-crystal-consortium/user-facilities/data-management-list) / [GR-ResQ](https://graphene.illinois.edu/gr-resq/) | Optional user-facility MBE/2D datasets | `data/external/list_2dcc/` |
| **MatBERT** *(optional encoder)* | [github.com/lbnlp/MatBERT](https://github.com/lbnlp/MatBERT) & [CederGroupHub/MatBERT-synthesis-classifier](https://github.com/CederGroupHub/MatBERT-synthesis-classifier) | Retrieval / paragraph baselines | `checkpoints/` (via `synplan acquire`) |
| **Qwen/Qwen3.5-9B** *(optional agent LLM)* | [huggingface.co/Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Optional conversational agent loop (`HF_HOME`) | `$HF_HOME` (via `synplan llm-download`) |

---

## Building Data & Training All Models

### 1. Acquire & Unify Datasets
```bash
# 1a. Download core datasets & build records.parquet + splits
synplan acquire A_kononova2019 B_lee2025_impurity
synplan publication-years
synplan preprocess
synplan splits

# 1b. Acquire thin-film datasets (HTEM, PARADIM, AtomicLimits, PLD-BERT) & unify under NOMAD schema
PYTHONPATH=. python scripts/acquire_and_unify_nomad_data.py
```

### 2. Rebuild Physics Reference Tables
```bash
# Build JANAF, NASA CEA, NIST diffusion, and Materials Project caches (set MP_API_KEY in .env)
PYTHONPATH=. python -m synthesis_planner.data.parsers.janaf_thermo
PYTHONPATH=. python -m synthesis_planner.data.parsers.nasa_cea_thermo
PYTHONPATH=. python -m synthesis_planner.data.parsers.nist_diffusion
```

### 3. Train Core Process-First Models & Matched Baselines
```bash
# Train Stage 1 (ProcessProtocolPredictor), Stage 2 (ProcessPrecursorSelector), and Method-Agnostic selector
# Saved under checkpoints/process_first/
PYTHONPATH=. python scripts/train_and_eval_process_first.py

# Retrain Precursor-First ElementSelector, QuantileXGB, AtmosphereXGB, and leakage-free ImpurityXGB
# on the exact same (train_idx, val_idx) partition -> checkpoints/matched_partition/
PYTHONPATH=. python scripts/retrain_matched_comparative_models.py

# Train fair 6-method PrecursorToProcess baseline and run F02 comparison -> checkpoints/f02_multimethod_baseline/
PYTHONPATH=. python scripts/run_f02_fair_multimethod_comparison.py
```

### 4. *(Optional)* Train Auxiliary Experts & LoRA Agent
```bash
synplan llm-download
synplan build-trajectories
synplan train-sft
```

---

## Reproducing Validation & Verification Suites

Once datasets and checkpoints are built, verify the frozen configuration and regenerate all audit ledgers (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full details):

```bash
# Freeze resource & code hashes + run Phase 1–7 and R01–R09 validation
PYTHONPATH=. python scripts/freeze_phase1_implementation.py
PYTHONPATH=. python scripts/run_phase7_final_regression_and_verification.py
PYTHONPATH=. python scripts/run_remaining_tasks_r01_to_r09.py

# Final publication-level audits (F01–F05) & failure/demo adjudications
PYTHONPATH=. python scripts/run_f01_final_publication_statistics.py
PYTHONPATH=. python scripts/run_f02_fair_multimethod_comparison.py
PYTHONPATH=. python scripts/run_f03_published_route_diagnostic_audit.py
PYTHONPATH=. python scripts/run_f04_dataset_mixed_stage_audit.py
PYTHONPATH=. python scripts/run_f05_denominator_reconciliation_ledger.py
PYTHONPATH=. python scripts/run_targeted_adjudication_and_demo_audit.py
```

Key reconciled validation reports are included in `reports/validation/`:
- Authoritative results ledger: [reports/validation/FINAL_AUTHORITATIVE_RESULTS_LEDGER.md](reports/validation/FINAL_AUTHORITATIVE_RESULTS_LEDGER.md)
- Fair 6-method comparison: [reports/validation/F02_FAIR_MULTIMETHOD_COMPARISON.md](reports/validation/F02_FAIR_MULTIMETHOD_COMPARISON.md)
- Published-route diagnostic audit: [reports/validation/F03_PUBLISHED_ROUTE_DIAGNOSTIC_AUDIT.md](reports/validation/F03_PUBLISHED_ROUTE_DIAGNOSTIC_AUDIT.md)
- Dataset mixed-stage audit & corpus mapping: [reports/validation/F04_DATASET_MIXED_STAGE_AUDIT.md](reports/validation/F04_DATASET_MIXED_STAGE_AUDIT.md)
- Failure-mode adjudication & demo trace audit: [reports/validation/TARGETED_ADJUDICATION_AND_DEMO_AUDIT.md](reports/validation/TARGETED_ADJUDICATION_AND_DEMO_AUDIT.md)
