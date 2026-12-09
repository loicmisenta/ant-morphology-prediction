#!/bin/bash
#SBATCH --job-name=ant-preprocess
#SBATCH --partition=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source jobs/_common.sh

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python -u scripts/preprocess.py --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
