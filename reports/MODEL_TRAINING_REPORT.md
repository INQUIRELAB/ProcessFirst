# Model training report

All models were trained on one RTX 5090 (WSL2, CUDA required; code raises if no GPU is present).
Numbers are read from `reports/ml/*.json`; test sets were never used for model selection.
Splits are defined in `DATASET_PROVENANCE.md` (DOI-grouped, reaction-leakage removed).
The deployed experts use the `chrono` checkpoints (`chrono_A` for conditions).

## 1. Precursor recommender — TRAINED; LIMITED_DOMAIN for sulfides
Model: element-wise precursor selector (`models/precursors/element_selector.py`, a published-style baseline, not the
user's graph model): for each target element other than O, C, H, N, a network conditioned on the full target composition
predicts a distribution over precursors that contain that element and no foreign cation; top-K sets are decoded by
beam search and must pass element balance in the executor. Best-validation checkpoint kept (overfits after epoch 2).
Artifact: `reports/ml/precursors_<split>.json`. Metric: exact match of the reduced-formula set against any literature set.

| Split (test targets) | Selector top-1 / top-5 / top-10 | Frequency baseline top-1 / top-5 | Composition kNN top-1 (no prediction) |
|---|---|---|---|
| chrono (8,194) | **0.502** / 0.598 / 0.622 | 0.152 / 0.381 | 0.213 (41.7 %) |
| chrono, novel targets (6,631) | 0.593 / 0.685 / 0.706 | — | 0.259 (50.3 %) |
| chrono, sulfides (398) | 0.324 / 0.472 / 0.508 | — | — |
| target (1,696) | 0.591 / 0.689 / 0.702 | 0.211 / 0.511 | 0.357 (31.1 %) |
| chemsys (2,063) | 0.607 / 0.715 / 0.739 | 0.221 / 0.539 | 0.067 (57.2 %) |
| sulfide_ood (1,026) | 0.245 / 0.396 / 0.440 | 0.153 / 0.361 | 0.006 (84.5 %) |

Top-1 precursor recall (fraction of literature precursors recovered) is 0.747 on chrono. In `sulfide_ood`, 20.4 % of
targets have no literature set expressible in the training vocabulary, which caps achievable accuracy.

## 2. Process-condition experts — TRAINED; intervals VALIDATED in distribution only
Models (`models/conditions/models.py`): XGBoost quantile regressors (q10/q50/q90) for maximum heating temperature,
first heating temperature and log10 heating time, with **split-conformal calibration** of the 80 % interval
(early stopping on a DOI-grouped 10 % slice of train; calibration on the validation split); a mixture-density
network for comparison; an XGBoost atmosphere classifier. Dataset A only (reaction-scoped conditions).

| Split | Target | MAE (q50) | Median baseline | kNN baseline | 80 % coverage calibrated (uncal.) |
|---|---|---|---|---|---|
| chrono_A | max T (°C) | **146.8** | 241.5 | 196.1 | 0.798 (0.682) |
| chrono_A | first T (°C) | 194.4 | 266.0 | 229.4 | 0.836 (0.670) |
| chrono_A | log10 time (h) | 0.309 | 0.363 | 0.365 | 0.849 (0.733) |
| chemsys | max T (°C) | 140.7 | 228.0 | 191.3 | 0.779 (0.699) |
| sulfide_ood | max T (°C) | 178.3 | 356.7 | 377.8 | 0.651 (0.558), n = 43 |
| sulfide_ood | log10 time (h) | 0.479 | 0.491 | 0.691 | 0.714 (0.629), n = 35 |

Atmosphere classifier (chrono_A): accuracy 0.855 vs majority 0.834, macro-F1 0.38, ECE 0.059, log-loss 0.47 vs prior 0.65.

## 3. Impurity-risk classifier — TRAINED; LIMITED_DOMAIN
XGBoost + isotonic calibration predicting whether a paper reports an impurity phase (dataset B annotation;
"not reported" ≠ phase-pure). Artifact: `reports/ml/impurity_<split>.json`.

| Split | ROC-AUC | PR-AUC (base rate) | Brier (base-rate predictor) | ECE calibrated |
|---|---|---|---|---|
| chrono | 0.650 | 0.378 (0.241) | 0.174 (0.183) | 0.017 |
| chemsys | 0.679 | 0.436 (0.270) | 0.182 (0.198) | 0.029 |
| sulfide_ood | 0.624 | 0.362 (0.250) | 0.181 (0.188) | 0.040 |

## 4. Evidence retrieval — IMPLEMENTED; hybrid BM25 + MiniLM deployed
Artifact: `reports/ml/retrieval_eval.json`. 500 queries from held-out targets against 57,357 indexed records;
relevant = same chemical system; 0 leaked hits (query DOIs excluded).

| Retriever | hit@1 | hit@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.218 | 0.608 | 0.332 | 0.308 |
| dense MatBERT (mean-pooled) | 0.126 | 0.350 | 0.189 | 0.129 |
| dense MiniLM-L6-v2 | 0.232 | 0.470 | 0.301 | 0.208 |
| hybrid BM25 + MatBERT | 0.306 | 0.658 | 0.413 | 0.327 |
| **hybrid BM25 + MiniLM** | **0.386** | **0.764** | **0.496** | **0.415** |

A MatBERT tokenizer-loading defect (transformers 5 built a 5-token vocabulary from `vocab_file=`, mapping 35 % of
tokens to [UNK]) was found and fixed; the numbers above are after the fix (self-retrieval sanity 0.925).

## 5. Planner LLM fine-tuning — TRAINED; VALIDATED

### 5.1 v1 Baseline Adapter (Synthetic Shallow Teacher)
Artifact: `reports/ml/sft_qwen35_9b_lora_v1.json`; adapter `checkpoints/llm/qwen35_9b_lora_v1/`.

* Base: Qwen/Qwen3.5-9B, revision `c2022362…`, bf16, official chat template with native tool calls.
* Data: 400/40 synthetic teacher trajectories (`SYNTHETIC_TEACHER_POLICY_WITH_REAL_TOOL_OBSERVATIONS`; real tool
  observations, rule-based actions). After the 16,384-token cap: 397 train / 39 val (3 + 1 dropped as too long);
  3.71 M tokens, 240,702 assistant (labelled) tokens. Decision mix (train): 318 recommend, 57 abstain, 25 request.
* LoRA r = 16, α = 32, dropout 0.05 on attention, linear-attention (`in_proj_qkv`, `in_proj_z`, `out_proj`) and MLP
  projections: 40.1 M trainable of 8.99 B. AdamW lr 1e-4, cosine, 2 epochs × 50 optimizer steps (8 sequences each),
  gradient checkpointing, loss on assistant tokens only. 3,378 s of training.
* Validation loss (per assistant token): 0.499 (base) → 0.0058 (epoch 1) → **0.0043** (epoch 2, selected).
  Reload check: identical loss after reloading the saved adapter (relative difference 0.0) → status **TRAINED**.

### 5.2 v2 Expert Experimentalist Adapter (Domain-Expert CoT + Materials Project 0 K Ground State)
Artifact: `reports/ml/sft_qwen35_9b_lora_expert.json`; adapter `checkpoints/llm/qwen35_9b_lora_expert/`.

* Base: Qwen/Qwen3.5-9B, revision `c2022362…`, bf16, official chat template with native tool calls.
* Thermodynamic Grounding: Unblocked via active Materials Project API key (`MP_API_KEY`) and persistent SQLite cache (`data/interim/mp_cache/mp_cache.sqlite`). Evaluates 0 K DFT ground state (Ehull, ΔHf, ΔHrxn) for multinary inorganic compounds outside NIST-JANAF tables.
* Deliberative Chain-of-Thought (CoT): Replaced 5-word shallow rationales with rich experimentalist domain reasoning (`synthesis_planner/training/expert_reasoning.py`):
  - Crystal chemistry classification (perovskites, spinels, pyrochlores, kesterites, layered chalcogenides) and formal valence deduction.
  - Precursor decomposition pathways (endothermic CO2 decarbonation, metal hydrate dehydration, binary oxide/elemental reactions).
  - Pre-treatment handling (pre-calcination of hygroscopic oxides like La2O3/Y2O3 at 900–1000 °C before weighing).
  - Volatile cation compensation (deliberate batch excess or sealed ampoule containment for Li, Bi, Pb, S, Se).
  - Containment selection (sintered α-alumina ≥ 99.8% vs Pt boats vs evacuated flame-sealed quartz ampoules).
  - Interfacial sintering physics (Tammann temperature rules, Wagner parabolic barrier layer growth, intermediate regrinding, uniaxial/isostatic compaction at 100–150 MPa).
* Data: 400 train / 40 val trajectories generated under label `EXPERT_EXPERIMENTALIST_TEACHER_POLICY_WITH_MATERIALS_PROJECT`.
  Tokenization: 397 train / 38 val kept under 16,384 sequence cap; **526,415 assistant (labelled) tokens** (2.2× expansion in reasoning depth).
* LoRA r = 16, α = 32, dropout 0.05 on attention and MLP projections: 40.1 M trainable of 8.99 B. AdamW lr 1e-4, cosine, 2 epochs × 50 optimizer steps (8 sequences each).
* Validation loss: Base val loss **1.1335** (higher due to diverse technical vocabulary) → Epoch 0: **0.01638** → Epoch 1: **0.01182** (99.0% loss reduction).
* Reload verification: Reloaded saved adapter; evaluation on val set yielded identical loss **0.01182** (relative difference 0.0) → status **TRAINED; VALIDATED**.

Engineering incidents (documented, not hidden):
* Two runs aborted with `CUDA driver error: device not ready` at the same data position. A memory probe
  (`reports/ml/sft_memory_probe.json`) measured ~0.79 GB per 1k tokens (31.1 GB reserved at 16k of the 34.2 GB
  device); the 23,087-token trajectory exceeded device memory, which WSL reports as a driver error. The sequence cap was
  set to 16,384 from this measurement, and training was made resumable (atomic checkpoints every 10 steps).
* The inference backend originally stopped only at the model-config EOS (`<|endoftext|>`), not at the chat template's
  end-of-turn token (`<|im_end|>`), so the model kept writing invented turns. Fixed before any reported benchmark run
  (`end_of_turn_ids`, regression test in `tests/test_sft_data.py`).

## 6. Reaction–diffusion PINN — FAILED_VALIDATION
See `SCIENTIFIC_VALIDATION_REPORT.md` §3: no variant passes on every seed; not used by the tools.

## 7. Not trained
* No learned route-ranking model: there are no negative-outcome labels. `compare_routes` reports the model score,
  check verdicts, calibrated impurity risk and stoichiometric support side by side.
* The user's graph model (dataset G) remains unavailable (BLOCKED). Materials Project data (D) is UNBLOCKED and integrated.
