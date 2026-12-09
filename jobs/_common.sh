#!/bin/bash
# Shared runtime setup. Source from a job submitted at the repository root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${ANT_CONDA_ENV:-ant-morphology}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export WANDB_MODE="${WANDB_MODE:-online}"
export MPLBACKEND=Agg

resolve_config() {
    case "$1" in
        WL|HL|EL|TL) printf 'configs/%s.yaml\n' "$1" ;;
        *) printf '%s\n' "$1" ;;
    esac
}
