"""Compare three scale extraction methods against manual annotations."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.scale_ablation import analyze
from src.preprocessing.scale_extraction import scale_arguments

if __name__ == "__main__":
    args = scale_arguments(__doc__, ROOT, "analyze_scales")
    analyze(args.data_root, args.output, args.device, args.limit)
