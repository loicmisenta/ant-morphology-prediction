#!/bin/bash
#SBATCH --job-name=ant-extension
#SBATCH --partition=gpu
#SBATCH --account=cs-503
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${ANT_CONDA_ENV:-ant-morphology}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
TARGET="${1:?Usage: sbatch jobs/training_extension.sh WL classic [options]}"
GROUP="${2:?Specify classic, hog, neural or head_hog}"
shift 2
DEVICE=cuda
if [[ "$GROUP" == classic ]]; then DEVICE=cpu; fi
python -u scripts/train_extension.py "$TARGET" "$GROUP" --device "$DEVICE" --wandb-mode "${WANDB_MODE:-disabled}" "$@"
