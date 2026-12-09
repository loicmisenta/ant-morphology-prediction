#!/bin/bash
#SBATCH --job-name=wl-grid-cpu
#SBATCH --partition=academic
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
case "${1:-}" in
  priority_cpu|rest_cpu) ;;
  *) echo 'Usage: sbatch --array=... jobs/wl_grid_jed.sh priority_cpu|rest_cpu' >&2; exit 2 ;;
esac
exec bash jobs/wl_grid.sh "$@"
