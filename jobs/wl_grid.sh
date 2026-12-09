#!/bin/bash
#SBATCH --job-name=wl-grid
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source jobs/_common.sh
GROUP="${1:?Specify priority_cpu, priority_gpu, rest_cpu or rest_gpu}"
shift
case "$GROUP" in
  priority_cpu|rest_cpu) DEVICE=cpu ;;
  priority_gpu|rest_gpu) DEVICE=cuda ;;
  *) echo "Unknown group: $GROUP" >&2; exit 2 ;;
esac
INDEX="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
[[ "$INDEX" =~ ^[0-9]+$ ]] || { echo 'Invalid array index' >&2; exit 2; }
VARIANT=$(sed -n "$((10#$INDEX+1))p" "configs/wl_grid/$GROUP.txt")
[[ -n "$VARIANT" ]] || { echo 'Invalid array index' >&2; exit 2; }
# Use a portable data root and pinned historical campaign. Override via environment.
DATA="${ANT_DATA:-data/processed/unified_protocol}"
REF="${ANT_REFERENCE:-results/cluster/WL/full/20261208T144104816005Z-3282141}"
# Prevent command-line arguments from silently bypassing the checked data/cohort.
for arg in "$@"; do
  case "$arg" in
    --data*|--expected*|--config*|--device*)
      echo 'Set ANT_DATA / ANT_REFERENCE; config and device are determined by the array.' >&2
      exit 2 ;;
  esac
done
python - "$REF/manifest.json" "$DATA" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
for name in ('features', 'splits'):
    h = hashlib.sha256()
    with (Path(sys.argv[2]) / f'{name}.csv').open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != manifest[f'{name}_sha256']:
        raise RuntimeError(f'Historical data hash mismatch: {name}')
PY
if [[ "$DEVICE" == cuda ]]; then nvidia-smi; fi
exec python -u scripts/train.py \
    --config "configs/wl_grid/$VARIANT.yaml" \
    --data "$DATA" --device "$DEVICE" \
    --expected-cohort "$REF/common_development_ids.csv" \
    --output results/wl_grid --wandb-mode disabled "$@"
