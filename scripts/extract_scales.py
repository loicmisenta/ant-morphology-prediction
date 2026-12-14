"""Extract automatic scale calibrations by collection."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.scale_extraction import extract, scale_arguments

if __name__ == "__main__":
    args = scale_arguments(__doc__, ROOT, "extract_scales")
    extract(args.data_root, args.output, args.device, args.limit)
