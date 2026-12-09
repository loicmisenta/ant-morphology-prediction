#!/bin/bash
#SBATCH --job-name=ant-training
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source jobs/_common.sh

CONFIG=$(resolve_config "${1:?Usage: sbatch jobs/training.sh TARGET_OR_CONFIG [train.py arguments]}")
shift
[[ -f "$CONFIG" ]] || { echo "Configuration not found: $CONFIG" >&2; exit 2; }
nvidia-smi
exec python -u scripts/train.py --config "$CONFIG" --device cuda "$@"
