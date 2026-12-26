#!/usr/bin/env bash
#SBATCH --job-name=synplan-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Planner LLM: model download/verification, trajectory dataset, LoRA SFT.
# Requires >= 32 GB GPU memory for bf16 LoRA on the 9B model; pass --load-in-4bit otherwise
# via SFT_ARGS="--load-in-4bit".
source "${SYNPLAN_REPO:-$SLURM_SUBMIT_DIR}/scripts/slurm/common.sh"
python -m synthesis_planner.cli llm-download Qwen/Qwen3.5-9B
python -m synthesis_planner.cli build-trajectories
# shellcheck disable=SC2086
python -m synthesis_planner.cli train-sft ${SFT_ARGS:-}
