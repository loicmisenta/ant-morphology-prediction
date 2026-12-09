#!/bin/bash
#SBATCH --job-name=ant-tuning
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source jobs/_common.sh

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    exec python -u scripts/tune.py --index "$SLURM_ARRAY_TASK_ID" "$@"
else
    exec python -u scripts/tune.py "$@"
fi
