#!/usr/bin/env bash
#SBATCH --job-name=synplan-experts
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Learned experts, numerical verification and retrieval evaluation.
source "${SYNPLAN_REPO:-$SLURM_SUBMIT_DIR}/scripts/slurm/common.sh"
python -m synthesis_planner.cli train-precursors
python -m synthesis_planner.cli train-conditions
python -m synthesis_planner.cli train-impurity
python -m synthesis_planner.cli validate-thermo
python -m synthesis_planner.cli validate-pde
for v in v1 v2 v3; do
  python -m synthesis_planner.cli validate-pinn --variant "$v" --retrain
done
python -m synthesis_planner.cli eval-retrieval
