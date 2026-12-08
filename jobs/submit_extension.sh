#!/bin/bash
# Run from repository root. Pass --smoke for smoke jobs or --check-only for preflight jobs.
set -euo pipefail
mkdir -p logs
for target in WL HL EL TL; do
    for group in classic hog; do
        sbatch jobs/training_extension.sh "$target" "$group" "$@"
    done
done
sbatch jobs/training_extension.sh WL neural "$@"
sbatch jobs/training_extension.sh EL head_hog "$@"
