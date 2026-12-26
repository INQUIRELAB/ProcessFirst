#!/usr/bin/env bash
#SBATCH --job-name=synplan-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# End-to-end benchmark (resumable: finished queries are skipped on resubmission).
# ADAPTER must point to the LoRA adapter produced by llm.sbatch.
source "${SYNPLAN_REPO:-$SLURM_SUBMIT_DIR}/scripts/slurm/common.sh"
: "${ADAPTER:?set ADAPTER=checkpoints/llm/<run_name>}"
python -m synthesis_planner.cli benchmark --n-queries "${N_QUERIES:-48}" --adapter "$ADAPTER"
