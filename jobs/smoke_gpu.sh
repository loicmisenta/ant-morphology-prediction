#!/bin/bash
#SBATCH --job-name=ant-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export WANDB_MODE=disabled PYTHONNOUSERSITE=1
unset PYTHONPATH
source jobs/_common.sh
python -c 'import torch; print(torch.cuda.get_device_name(0))'
out="results/reproduction/smoke-${SLURM_JOB_ID:?Submit with sbatch}"
python -u scripts/train.py --config configs/WL.yaml --smoke --device cpu \
    --only SVR__LF__raw --output "$out/cpu"
python -u scripts/train.py --config configs/WL.yaml --smoke --device cuda \
    --only MaskCNN__LF__raw TabPFN__EFD_LF__raw --output "$out/gpu"
echo "Three-model smoke check passed. Results in $out"
