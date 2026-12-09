#!/bin/bash
#SBATCH --job-name=wl-grid
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${ANT_CONDA_ENV:-ant-morphology}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
GROUP="${1:?Specify priority_cpu, priority_gpu, rest_cpu or rest_gpu}"
shift
case "$GROUP" in
  priority_cpu|rest_cpu) DEVICE=cpu ;;
  priority_gpu|rest_gpu) DEVICE=cuda ;;
  *) echo "Unknown group: $GROUP" >&2; exit 2 ;;
esac
VARIANT=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "configs/wl_grid/$GROUP.txt")
[[ -n "$VARIANT" ]] || { echo "Invalid array index" >&2; exit 2; }
REF=results/cluster/WL/full/20261208T144104816005Z-3282141
DATA=/scratch/misenta/ant_wl_grid/data
# Validate the data against the original campaign before any fitting.
python - "$REF/manifest.json" "$DATA" <<'PY'
import hashlib,json,sys
from pathlib import Path
manifest=json.loads(Path(sys.argv[1]).read_text())
for name in ('features','splits'):
    h=hashlib.sha256()
    with (Path(sys.argv[2])/f'{name}.csv').open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    if h.hexdigest()!=manifest[f'{name}_sha256']:
        raise RuntimeError(f'Historical data hash mismatch: {name}')
PY
if [[ "$DEVICE" == cuda ]]; then nvidia-smi; fi
python -u scripts/train.py \
    --config "configs/wl_grid/$VARIANT.yaml" \
    --data "$DATA" \
    --device "$DEVICE" \
    --expected-cohort "$REF/common_development_ids.csv" \
    --output results/wl_grid \
    --wandb-mode disabled "$@"
