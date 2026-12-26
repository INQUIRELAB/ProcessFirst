# Implementation status

Labels: **IMPLEMENTED** (code exists, unit-tested) · **TRAINED** (learned weights produced and reload-checked) ·
**VALIDATED** (passes a pre-registered numerical/statistical check) · **LIMITED_DOMAIN** (valid only in a stated
domain) · **BLOCKED** (needs something unavailable) · **FAILED_VALIDATION**.
Details and numbers: `SCIENTIFIC_VALIDATION_REPORT.md`, `MODEL_TRAINING_REPORT.md`, `END_TO_END_BENCHMARK.md`,
`BLOCKERS_AND_LIMITATIONS.md`, `DATASET_PROVENANCE.md`.

## Environment
WSL2 Ubuntu, Python 3.12 venv `.venv`, torch 2.11.0+cu128, transformers 5.21.0, peft 0.21.2,
flash-linear-attention 0.6.0; RTX 5090 (34.2 GB). Every GPU entry point calls `hardware.require_cuda()` and raises
without CUDA. Pinned environment: `requirements.lock.txt` (179 packages); model and dataset checksums in `data/manifests/`.

## Components

| Component | Code | Status |
|---|---|---|
| Dataset acquisition with checksums (A, B, C, E, F, Qwen) | `data/acquire.py`, `models/llm/download.py` | IMPLEMENTED |
| Materials Project (D) | `data/sources.py` (reads `MP_API_KEY` only) | **BLOCKED** (key not set) |
| User graph model (G) | `models/precursors/interface.py` (`UserGraphModelAdapter`) | **BLOCKED** (artifact absent) |
| Formula parsing / normalisation / flags / dedup | `chem/formula.py`, `data/preprocess.py` | IMPLEMENTED (tests) |
| Publication years (OpenAlex → Crossref) | `data/publication_meta.py` | IMPLEMENTED (65,794/65,794 DOIs) |
| Leakage-aware splits (chrono, chrono_A, target, chemsys, sulfide_ood) | `data/splits.py` | IMPLEMENTED |
| Typed actions (14) + JSON schemas | `agents/schemas/actions.py` | IMPLEMENTED (tests) |
| Planner / physical state | `agents/state/*.py` | IMPLEMENTED (tests) |
| Tool executor + non-bypassable recommendation guard | `agents/tools/executor.py` | IMPLEMENTED, VALIDATED by tests |
| Stateful LLM planning loop (native tool calls, budget, traces) | `agents/planner/loop.py` | IMPLEMENTED |
| LLM backend (Qwen3.5-9B, official template, LoRA attach) | `models/llm/backend.py` | IMPLEMENTED |
| JANAF thermochemistry, reaction ΔG(T), Gibbs minimiser, closed-system LP | `physics/thermodynamics/*` | VALIDATED; LIMITED_DOMAIN (JANAF coverage) |
| Volatility / transport loss bounds | `physics/volatility/transport.py` | IMPLEMENTED; LIMITED_DOMAIN |
| Redox predominance under atmosphere potentials | `physics/thermodynamics/potentials.py` | VALIDATED (path consistency); LIMITED_DOMAIN |
| Competing phases (equilibrium assemblage) | executor `evaluate_competing_phases` | IMPLEMENTED; LIMITED_DOMAIN (JANAF only, MP blocked) |
| Solid-state diffusion kinetics (D1 parabolic, D3 Jander, D4 Ginstling–Brounshtein; Arrhenius D(T)) | `physics/kinetics/solid_state.py` | IMPLEMENTED (integral vs ODE cross-check per call); needs user/literature D0, Ea |
| Reaction–diffusion: MOL (SciPy) and FiPy solvers | `physics/diffusion/reaction_diffusion.py` | **VALIDATED** (orders 2 / 1, exact solution) |
| Reaction–diffusion PINN | `physics/pinn/rd_pinn.py` | TRAINED; **FAILED_VALIDATION** (seed-dependent; not used by tools) |
| Precursor recommender (element selector) | `models/precursors/element_selector.py` | TRAINED; LIMITED_DOMAIN for sulfides |
| Process-condition experts (quantile XGB + conformal, MDN, atmosphere) | `models/conditions/*`, `training/conditions_pipeline.py` | TRAINED; intervals VALIDATED in distribution; LIMITED_DOMAIN OOD |
| Impurity-risk classifier | `training/impurity_pipeline.py` | TRAINED; LIMITED_DOMAIN (AUC 0.62–0.68) |
| Retrieval (BM25 + dense, hybrid) | `models/retrieval/hybrid.py` | IMPLEMENTED; evaluated (hybrid MiniLM deployed) |
| Route ranking | executor `compare_routes` (multi-criteria, non-learned) | IMPLEMENTED; no learned ranker (no negative labels) |
| Synthesis-paragraph classifier (F2), ULSA actions (C) | — | acquired only; not integrated or validated |
| Teacher trajectories (synthetic, real observations) | `training/trajectories.py` | IMPLEMENTED (440 trajectories) |
| SFT data builder (assistant-only labels, prefix-verified) | `training/sft_data.py` | IMPLEMENTED (tests) |
| LoRA SFT (resumable) | `training/sft_lora.py` | **TRAINED** (`qwen35_9b_lora_v1`, reload-checked) |
| End-to-end benchmark (A–E, ablations, references, bootstrap CIs) | `evaluation/e2e_benchmark.py` | IMPLEMENTED; results in `END_TO_END_BENCHMARK.md` |
| CLI | `cli.py` (`synplan env | stages | plan | <stage>`) | IMPLEMENTED |
| Slurm scripts | `scripts/slurm/*.sbatch`, `common.sh` | IMPLEMENTED (`bash -n` clean); **not executed** (no Slurm) |

## Safety properties enforced in code
* The LLM cannot produce a recommendation without passing the executor guard (current-temperature thermodynamics,
  volatility and redox records; no failed check; gas reactants supplied; inventory after guaranteed losses sufficient;
  every warning/unknown acknowledged). Disabling a tool cannot bypass it.
* Every terminal recommendation is labelled `PREDICTION_REQUIRES_HUMAN_REVIEW`; no code path controls equipment.
* Missing data → explicit `missing_data` / `unknown`; no scientific value is hard-coded or substituted.

## Tests
`pytest synthesis_planner/tests`: 50 passed (2026-10-27, after all code changes; includes the `gpu`, `llm` and
`data` markers).

## Headline end-to-end result (details in `END_TO_END_BENCHMARK.md`)
On 48 held-out chrono-test queries, the full system recommends 79 % of the time and every recommendation passes
the independent physical audit. It abstains or requests information otherwise.
On literature precursor agreement it does not beat the non-LLM ML pipeline (exact match over all queries 0.46 versus
0.52, within the intervals). Its contribution is guarded decision-making, not better routes.
Retrieval made no measurable difference for the fine-tuned model.
The base LLM with tools never recommended: in 83 % of queries it requested `MP_API_KEY`.
