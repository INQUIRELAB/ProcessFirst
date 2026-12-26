# End-to-End Reproduction Guide

This guide lists the exact commands, deterministic random seeds, and validation steps to rebuild all datasets, trained checkpoints, and verification reports from a clean clone.

## 1. Environment & Configurable Destinations

All directories resolve relative to the repository root by default via [synthesis_planner/paths.py](synthesis_planner/paths.py) and can be redirected with environment variables:

- `SYNPLAN_REPO`: Repository root (default: parent of `synthesis_planner/`)
- `SYNPLAN_DATA`: Data root (default: `./data`)
- `SYNPLAN_CHECKPOINTS`: Trained model checkpoints root (default: `./checkpoints`)
- `HF_HOME`: Hugging Face model cache (default: `~/.cache/huggingface`)
- `MP_API_KEY`: Materials Project API key loaded from `.env` (see [.env.example](.env.example))

Tested environment: Python `3.12` (`>=3.11` required per [pyproject.toml](pyproject.toml)), CUDA GPU enabled for PyTorch and XGBoost stages. Exact pinned versions are recorded in [requirements.lock.txt](requirements.lock.txt).

## 2. Deterministic Seeds & Dataset Splits

| Cohort / Procedure | Rule / Seed | Reconciled Size |
|---|---|---|
| Unified Corpus (`nomad_unified_processes.parquet`) | Excludes 81 `Frozen_N30` matches and unparseable targets; DOI-grouped split | `81,022` (`train=64,724`, `val=8,374`, `test=7,924`) |
| `Stratified_N220` | `np.random.default_rng(77)` on bulk (`n=120`) + `100` eligible thin films | `220` (`G=218` DOIs; `119` HTEM-collapsed) |
| `Natural_Uniform_N220` | `np.random.default_rng(42)` on held-out `test_idx` | `220` (`G=217` DOIs) |
| `Cleaned_External_N137` | `2021–2024` records disjoint from train/val chemsys + all `348` dev DOIs | `137` (`G=117` DOIs; `102` with GT temperature) |
| `F01` Bootstrap | `seed=42`, `10,000` DOI-clustered resamples | `10,000` iterations |
| `F04` Inspection Samples | `np.random.default_rng(2026)`, `n = min(100, total_flagged)` per cohort | `24`, `100/165`, `100/1341`, `100/400` |

## 3. Complete Ordered Pipeline

```bash
# 1. Data download & solid-state preprocessing
synplan acquire A_kononova2019 B_lee2025_impurity
synplan publication-years
synplan preprocess
synplan splits

# 2. Multi-process NOMAD unification (HTEM, PARADIM, AtomicLimits, PLD-BERT)
PYTHONPATH=. python scripts/acquire_and_unify_nomad_data.py

# 3. Physics reference tables (JANAF, NASA CEA, NIST diffusion)
PYTHONPATH=. python -m synthesis_planner.data.parsers.janaf_thermo
PYTHONPATH=. python -m synthesis_planner.data.parsers.nasa_cea_thermo
PYTHONPATH=. python -m synthesis_planner.data.parsers.nist_diffusion

# 4. Train neural & tabular predictors on identical leakage-free partitions
PYTHONPATH=. python scripts/train_and_eval_process_first.py
PYTHONPATH=. python scripts/retrain_matched_comparative_models.py

# 5. Run Phase 1 freeze & Phases 2–7 validation
PYTHONPATH=. python scripts/freeze_phase1_implementation.py
PYTHONPATH=. python scripts/run_phase2_controlled_validation.py
PYTHONPATH=. python scripts/run_phase3_context_and_method_validation.py
PYTHONPATH=. python scripts/run_phase4_dataset_integrity_and_leakage.py
PYTHONPATH=. python scripts/run_phase5_physical_verification.py
PYTHONPATH=. python scripts/run_phase6_statistical_and_sensitivity.py
PYTHONPATH=. python scripts/run_phase7_final_regression_and_verification.py

# 6. Run R01–R09, F01–F05, and targeted failure/demo adjudication
PYTHONPATH=. python scripts/run_remaining_tasks_r01_to_r09.py
PYTHONPATH=. python scripts/run_f01_final_publication_statistics.py
PYTHONPATH=. python scripts/run_f02_fair_multimethod_comparison.py
PYTHONPATH=. python scripts/run_f03_published_route_diagnostic_audit.py
PYTHONPATH=. python scripts/run_f04_dataset_mixed_stage_audit.py
PYTHONPATH=. python scripts/run_f05_denominator_reconciliation_ledger.py
PYTHONPATH=. python scripts/run_targeted_adjudication_and_demo_audit.py
```

## 4. Unit & Integration Verification

Run the frozen physics and operating-domain tests (requires physics reference data tables once built):

```bash
PYTHONPATH=. pytest -q \
  synthesis_planner/tests/test_operating_domain_and_pvd_conservation.py \
  synthesis_planner/tests/test_process_first_and_solution_thermo.py \
  synthesis_planner/tests/test_process_representations.py \
  synthesis_planner/tests/test_thermo_integrity_audit.py \
  synthesis_planner/tests/test_thermodynamic_verification.py
```

Note on full `pytest -q synthesis_planner/tests`: in the frozen reference snapshot, `362` tests pass and `2` unrelaxed legacy Stage-1/Stage-3 agent tests fail (`test_candidate_recovery.py::test_1_blocked_candidate_triggers_alternative_evaluation` and `test_stage3_2_objective_aware_planning.py::test_missing_finite_temperature_thermo_not_fabricated`).
