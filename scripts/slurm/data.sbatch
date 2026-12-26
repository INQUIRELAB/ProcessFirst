#!/usr/bin/env bash
#SBATCH --job-name=synplan-data
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Dataset acquisition, normalisation and splits.
source "${SYNPLAN_REPO:-$SLURM_SUBMIT_DIR}/scripts/slurm/common.sh"
python -m synthesis_planner.cli acquire
python -m synthesis_planner.cli publication-years
python -m synthesis_planner.cli preprocess
python -m synthesis_planner.cli splits
