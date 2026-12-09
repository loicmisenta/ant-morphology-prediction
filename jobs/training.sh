#!/bin/bash
#SBATCH --job-name=ant-training
#SBATCH --partition=gpu
#SBATCH --account=cs-433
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
export WANDB_MODE="${WANDB_MODE:-online}"
export MPLBACKEND=Agg

TARGET="${1:?Usage: sbatch jobs/training.sh HL [--smoke] [--only experiment ...]}"
shift
nvidia-smi
python -u scripts/train.py --config "configs/${TARGET}.yaml" "$@"
