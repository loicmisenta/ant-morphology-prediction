#!/bin/bash
#SBATCH --job-name=ant-tuning
#SBATCH --partition=gpu
#SBATCH --account=cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${ANT_CONDA_ENV:-ant-morphology}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export WANDB_MODE="${WANDB_MODE:-online}"
export MPLBACKEND=Agg

# Historical Slurm arrays keep their original index semantics.
# A normal sbatch job forwards --target/--model (or an explicit --index).
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    python -u scripts/tune.py --index "$SLURM_ARRAY_TASK_ID" "$@"
else
    python -u scripts/tune.py "$@"
fi
