#!/bin/bash
# Run after installing the data in a fresh checkout. Uses the archived scale CSVs.
#SBATCH --job-name=ant-rebuild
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE=disabled

run="data/processed/rebuilt-${SLURM_JOB_ID:?Submit this script with sbatch}"
results="results/reproduction/$SLURM_JOB_ID"
reference=data/processed/unified_protocol
test -f data/Morphology/mor_dig.RData || { echo 'Install --raw or --all first.' >&2; exit 1; }
echo "Rebuilding in $run. Results in $results."
python -u - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device available in the allocation")
print(torch.__version__, torch.cuda.get_device_name(0))
PY
python -u scripts/preprocess.py --workers "${SLURM_CPUS_PER_TASK:-1}" --output "$run"
if [[ -f "$reference/splits.csv" ]]; then
    python -u scripts/compare_preprocessing.py --reference "$reference" --rebuilt "$run"
else
    echo "Raw-only installation. No archive available for comparison."
fi
python -u scripts/train.py --config configs/WL.yaml --data "$run" --output "$results/benchmark" \
    --only SVR__LF__raw --device cpu
python -u scripts/train.py --config configs/WL.yaml --data "$run" --output "$results/benchmark" \
    --only MaskCNN__LF__raw --device cuda --smoke
python -u scripts/tune.py --index 2 --limit 2 --data "$run" --output "$results/tuning" --device cpu
echo "Reproduction check passed. Data: $run. Results: $results."
