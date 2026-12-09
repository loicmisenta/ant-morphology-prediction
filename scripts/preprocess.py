#!/usr/bin/env python3
"""Build the historical unified morphology dataset from original images without Jupyter.

Uses the same preprocessing parameters and functions as 00_preprocessing.ipynb.
Run with --smoke first; use a new output directory for every full reproduction.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASS_MAP = {"head": 1, "thorax": 2, "abdomen": 3}
TARGETS = ["WL", "HL", "EL", "TL"]
SEED = 42
SCALE_THRESHOLD = 0.10
IMAGE_SIZE = (224, 224)
MARGIN = 0.12
HOG_KW = dict(orientations=9, pixels_per_cell=(16, 16),
              cells_per_block=(2, 2), feature_vector=True)
PARAMS = dict(image_size=IMAGE_SIZE, margin=MARGIN, largest_component=False,
              remove_background=True, background=255, compute_efd=True,
              compute_hog=True, save_masks=True, save_photos=True,
              save_multichannel=True, efd_params={"order": 10, "normalize": True})


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "data",
                   help="Root containing the original dataset (or its Morphology subdirectory).")
    p.add_argument("--legacy-dir", type=Path,
                   help="Optional legacy mode: read existing historical intermediate CSVs instead of rebuilding.")
    p.add_argument("--rdata", type=Path, help="Override reference RData path.")
    p.add_argument("--images", type=Path, help="Override original image root (contains original/ and mask/).")
    p.add_argument("--scales", type=Path, default=ROOT / "extract_results", help="Directory of saved automatic scale CSVs.")
    p.add_argument("--annotations", type=Path, help="Override WL_digitalized.txt path.")
    p.add_argument("--reference-splits", type=Path, action="append", default=[], help="Archived partitions.csv or unified splits.csv to verify; repeatable.")
    p.add_argument("--prepare-only", action="store_true", help="Build and validate historical metadata/partitions only; no unified features.")
    p.add_argument("--output", type=Path, help="New output directory; existing directories are refused.")
    p.add_argument("--path-root", type=Path, default=ROOT,
                   help="Base directory for relative paths in the historical CSV.")
    p.add_argument("--path-map", nargs=2, action="append", default=[], metavar=("OLD", "NEW"),
                   help="Replace an old source path prefix with a local path; repeat as needed.")
    p.add_argument("--workers", type=int, default=1,
                   help="Number of CPU worker processes (default: 1).")
    p.add_argument("--smoke", action="store_true", help="Process a small development-only sample.")
    p.add_argument("--smoke-n", type=int, default=15)
    return p.parse_args()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def resolve_source(value, base, mappings):
    import pandas as pd

    if pd.isna(value):
        return None
    raw = str(value).replace("\\", "/")
    # Prefer the longest prefix, so a specific mapping wins over a broad one.
    for old, new in sorted(mappings, key=lambda x: len(x[0]), reverse=True):
        prefix = old.replace("\\", "/").rstrip("/")
        windows = len(prefix) >= 2 and prefix[1] == ":" or prefix.startswith("//")
        lhs, rhs = (raw.casefold(), prefix.casefold()) if windows else (raw, prefix)
        if lhs == rhs or lhs.startswith(rhs + "/"):
            tail = raw[len(prefix):].lstrip("/")
            return str((Path(new).expanduser() / tail).resolve())
    path = Path(raw).expanduser()
    if not path.is_absolute() and len(raw) >= 2 and raw[1] == ":":
        # On Linux this is an unmapped Windows path, not a relative path.
        return None
    return str((base / path).resolve())


def load_metadata(args):
    import numpy as np
    import pandas as pd
    import pyreadr
    data = args.data_root.expanduser().resolve()
    from prepare_metadata import build_metadata, verify_partitions

    rdata = args.rdata or next((p for p in [data / "mor_dig.RData", data / "Morphology/mor_dig.RData"] if p.is_file()), None)
    if rdata is not None:
        rdata = rdata.expanduser().resolve()
    if rdata is None or not rdata.is_file():
        raise FileNotFoundError(f"Missing mor_dig.RData under {data}; use --rdata.")
    rdata = rdata.expanduser().resolve()
    references = [p.expanduser().resolve() for p in args.reference_splits]
    # Automatically verify against any existing historical split files, but never require them.
    for p in (data / "processed/wl/partitions.csv", data / "processed/unified_protocol/splits.csv"):
        if p.is_file() and p.resolve() not in references:
            references.append(p.resolve())
    if args.legacy_dir is not None:
        old = args.legacy_dir.expanduser().resolve()
        raw = pd.read_csv(old / "dataset_preprocessing.csv", dtype={"specimen_id": str})
        old_splits = pd.read_csv(old / "partitions.csv", dtype={"specimen_id": str})
        verify_partitions(old_splits, references)
    else:
        images = args.images or rdata.parent / "images"
        annotations = args.annotations or rdata.parent / "WL_digitalized.txt"
        raw, old_splits = build_metadata(rdata, images.expanduser().resolve(),
            args.scales.expanduser().resolve(), annotations.expanduser().resolve(), args.workers, references)
    if args.prepare_only:
        return raw, old_splits, None
    from src.training.splits import validate_splits

    r = pyreadr.read_r(str(rdata))
    measurements = r["mor_dig"].reset_index(drop=True)
    ids = r["ant"]["ant"].reset_index(drop=True).astype("string").str.strip()
    require(len(ids) == len(measurements) and ids.notna().all() and ids.is_unique,
            "Invalid reference specimen IDs.")
    reference = measurements[TARGETS].apply(pd.to_numeric, errors="coerce").assign(specimen_id=ids)
    for frame in (raw, old_splits, reference):
        require(frame["specimen_id"].notna().all(), "Missing specimen ID.")
        frame["specimen_id"] = frame["specimen_id"].astype(str).str.strip()
        require(frame["specimen_id"].is_unique, "Duplicate specimen IDs.")

    splits = old_splits[["specimen_id", "split", "validation_fold"]].copy()
    dev = splits["split"].eq("development")
    require(set(splits.loc[dev, "validation_fold"]) == set(range(1, 6)), "Unexpected historical folds.")
    splits["fold"] = -1
    splits.loc[dev, "fold"] = splits.loc[dev, "validation_fold"].astype(int) - 1
    splits = splits.drop(columns="validation_fold")
    validate_splits(splits)
    source_columns = ["specimen_id", "image_path", "mask_path", "mm_per_px",
                      "mm_per_px_manual", "scale_comments"]
    metadata_all = splits.merge(raw[source_columns], on="specimen_id", validate="one_to_one")
    metadata_all = metadata_all.merge(reference, on="specimen_id", validate="one_to_one")
    require(len(metadata_all) == len(splits), "A historical specimen is missing.")

    scale = pd.to_numeric(metadata_all["mm_per_px"], errors="coerce")
    manual = pd.to_numeric(metadata_all["mm_per_px_manual"], errors="coerce")
    invalid = ~np.isfinite(scale) | scale.le(0)
    manual = manual.where(np.isfinite(manual) & manual.gt(0))
    relative_error = (scale / manual - 1).abs()
    disagreement = relative_error.gt(SCALE_THRESHOLD)
    uncertain = metadata_all["scale_comments"].str.contains(r"assum|please check|\bweak\b", case=False, na=False)
    metadata_all["mm_per_pixel"] = scale
    metadata_all["scale_relative_error"] = relative_error
    metadata_all["scale_excluded"] = invalid
    metadata_all["scale_disagreement"] = disagreement
    metadata_all["scale_uncertain"] = uncertain

    resolver = partial(resolve_source, base=args.path_root.expanduser().resolve(), mappings=args.path_map if args.legacy_dir else [])
    for column in ["image_path", "mask_path"]:
        metadata_all[column] = metadata_all[column].map(resolver)
    metadata = metadata_all.loc[~metadata_all["scale_excluded"]].copy()
    missing_paths = metadata[["image_path", "mask_path"]].apply(
        lambda col: col.map(lambda p: not isinstance(p, str) or not Path(p).is_file()))
    if missing_paths.any().any():
        print(metadata.loc[missing_paths.any(axis=1), ["specimen_id", "image_path", "mask_path"]].head().to_string(index=False))
        raise FileNotFoundError("Some source paths are invalid. Check --path-root and --path-map.")
    print("Historical cohort:", len(metadata_all), flush=True)
    print(splits.groupby(["split", "fold"]).size().to_string(), flush=True)
    print("Retained:", len(metadata), "| Excluded:", int(invalid.sum()), flush=True)
    print("Flagged OCR:", int(uncertain.sum()), "| Manual disagreements:", int(disagreement.sum()), flush=True)
    if metadata["split"].eq("development").sum() != 2804:
        print("WARNING: available development cohort differs from historical WL reference (2804).", flush=True)
    if args.smoke:
        pool = metadata.loc[metadata["split"].eq("development")]
        metadata = pool.sample(min(args.smoke_n, len(pool)), random_state=SEED)
    metadata = metadata.sort_values("specimen_id").reset_index(drop=True)
    require(not metadata.empty, "No specimens to process.")
    return metadata, metadata_all, splits


def preview_check(metadata):
    import numpy as np
    from src.preprocessing.io import load_image, load_mask

    for row in metadata.loc[metadata["split"].eq("development")].head(3).itertuples(index=False):
        image, labels = load_image(row.image_path), load_mask(row.mask_path)
        require(image.shape[:2] == labels.shape, f"Image/mask mismatch: {row.specimen_id}")
        unknown = set(np.unique(labels)) - {0, *CLASS_MAP.values()}
        require(not unknown, f"Unexpected labels for {row.specimen_id}: {unknown}")


def historical_head_hog(record):
    import cv2
    import numpy as np
    from PIL import Image
    from skimage.feature import hog
    from src.preprocessing.io import load_mask

    labels = load_mask(record["mask_path"])
    unknown = set(np.unique(labels)) - {0, *CLASS_MAP.values()}
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    ys, xs = np.nonzero(labels == CLASS_MAP["head"])
    if not len(xs):
        raise ValueError("Empty head mask")
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    with Image.open(record["image_path"]) as im:
        if im.size != labels.shape[::-1]:
            raise ValueError("Photo/mask shape mismatch")
        arr = np.array(im.crop(box).convert("L"))
    h, w = arr.shape
    factor = 128 / max(h, w)
    resized = cv2.resize(arr, (max(1, round(w * factor)), max(1, round(h * factor))),
                         interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    canvas = np.full((128, 128), 255, dtype=np.uint8)
    y, x = (128 - resized.shape[0]) // 2, (128 - resized.shape[1]) // 2
    canvas[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    return hog(canvas, **HOG_KW)


def worker_init():
    import cv2
    # One native OpenCV thread per process avoids nested parallelism.
    cv2.setNumThreads(1)


def process_one(task, output):
    import cv2
    import numpy as np
    from src.preprocessing.dataset import process_specimen

    index, record = task
    result, errors = process_specimen(record, label_map=CLASS_MAP, output_dir=output,
                                      sample_index=index, **PARAMS)
    try:
        vector = historical_head_hog(record)
        hog_error = None
    except (ValueError, OSError, cv2.error) as exc:
        vector = np.full(1764, np.nan)
        hog_error = {"specimen_id": record["specimen_id"], "part": "head",
                     "stage": "historical_hog", "error": str(exc)}
    return result, errors, vector, hog_error


def build_parallel(metadata, output, workers):
    import numpy as np
    import pandas as pd
    from skimage.feature import hog
    from src.preprocessing.io import validate_metadata

    validate_metadata(metadata, id_column="specimen_id")
    hog_columns = [f"head_photo_hog_{i:04d}" for i in range(len(hog(np.zeros((128, 128)), **HOG_KW)))]
    require(len(hog_columns) == 1764, "Unexpected historical HOG dimension.")
    tasks = enumerate(metadata.to_dict(orient="records"))
    worker = partial(process_one, output=output)
    rows, errors, hog_rows, hog_errors = [], [], [], []

    def consume(results):
        for i, (result, specimen_errors, vector, hog_error) in enumerate(results, 1):
            rows.append(result)
            errors.extend(specimen_errors)
            hog_rows.append(dict(zip(hog_columns, vector), specimen_id=result["specimen_id"]))
            if hog_error is not None:
                hog_errors.append(hog_error)
            if i % 100 == 0 or i == len(metadata):
                print(f"Processed {i}/{len(metadata)}", flush=True)

    if workers == 1:
        worker_init()
        consume(map(worker, tasks))
    else:
        # map preserves the original order and sample_index used in filenames.
        with ProcessPoolExecutor(max_workers=workers, initializer=worker_init,
                                 mp_context=mp.get_context("spawn")) as pool:
            consume(pool.map(worker, tasks, chunksize=1))
    features = pd.DataFrame(rows)
    require(len(features) == len(metadata) and features["specimen_id"].is_unique,
            "Invalid processed specimen count or IDs.")
    hog_table = pd.DataFrame(hog_rows)
    features = features.drop(columns=hog_columns, errors="ignore").merge(
        hog_table, on="specimen_id", validate="one_to_one")
    errors = pd.DataFrame(errors + hog_errors, columns=["specimen_id", "part", "stage", "error"])
    return features, errors


def finish(features, errors, metadata, metadata_all, splits, output):
    import numpy as np
    import pandas as pd
    from src.training.splits import attach_splits, save_splits
    from src.features.feature_sets import get_feature_set
    from src.preprocessing.dataset import select_target_data, load_model_inputs

    features = attach_splits(features, splits)
    quality = ["scale_comments", "scale_relative_error", "scale_disagreement", "scale_uncertain"]
    features = features.drop(columns=quality, errors="ignore").merge(
        metadata[["specimen_id"] + quality], on="specimen_id", validate="one_to_one")
    dev = features.loc[features["split"].eq("development")]
    checks = []
    for target in TARGETS:
        columns = get_feature_set("LF", prefix="head") if target == "EL" else None
        selected, cols, visual_column = select_target_data(dev, target, "LF", columns=columns)
        checks.append({"target": target, "development_available": len(selected), "features": len(cols),
                       "development_total": len(dev)})
        require(not selected.empty, f"No usable development rows for {target}.")
        X, y = load_model_inputs(selected.head(3), target, cols, visual_column)
        require(X.shape[0] == len(y) and np.isfinite(X).all(), f"Invalid model inputs: {target}")
    print(pd.DataFrame(checks).to_string(index=False), flush=True)
    for modality in ("mask", "photo"):
        selected, cols, visual_column = select_target_data(dev, "WL", "SIZES", modality=modality)
        (visual, numeric), y = load_model_inputs(selected.head(3), "WL", cols, visual_column)
        require(visual.shape[0] == numeric.shape[0] == len(y), f"Invalid {modality} inputs.")
        print(modality, visual.shape, visual.dtype, numeric.shape, y.shape, flush=True)
    features.to_csv(output / "features.csv", index=False)
    errors.to_csv(output / "errors.csv", index=False)
    metadata_all.to_csv(output / "metadata_quality.csv", index=False)
    save_splits(splits, output / "splits.csv")
    if not errors.empty:
        print(errors.groupby(["part", "stage"]).size().to_string(), flush=True)
    print(f"Features: {features.shape} | Errors: {len(errors)}", flush=True)


def main():
    args = arguments()
    require(args.workers >= 1 and args.smoke_n >= 1, "Worker and smoke counts must be positive.")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation:
        require(args.workers <= int(allocation), "--workers exceeds SLURM_CPUS_PER_TASK.")
    # Set native thread counts before loading NumPy/scipy in the parent or workers.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    require(args.legacy_dir is not None or not args.path_map, "--path-map is for --legacy-dir mode; use --images for raw data.")
    require(not (args.prepare_only and args.smoke), "Choose --prepare-only or --smoke, not both.")
    default_name = "metadata_reconstructed" if args.prepare_only else ("unified_protocol_smoke" if args.smoke else "unified_protocol")
    output = (args.output or args.data_root / "processed" / default_name).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new --output directory.")
    print(f"Output: {output} | CPU workers: {args.workers} | Smoke: {args.smoke}", flush=True)
    metadata, metadata_all, splits = load_metadata(args)
    if args.prepare_only:
        output.mkdir(parents=True, exist_ok=False)
        metadata.to_csv(output / "dataset_preprocessing.csv", index=False)
        metadata_all.to_csv(output / "partitions.csv", index=False)
        print(f"METADATA PREPARATION COMPLETE: {output}", flush=True)
        return
    preview_check(metadata)
    output.mkdir(parents=True, exist_ok=False)
    features, errors = build_parallel(metadata, output, args.workers)
    finish(features, errors, metadata, metadata_all, splits, output)
    print("SMOKE TEST PASSED (not a training dataset)" if args.smoke else "FULL PREPROCESSING COMPLETE", flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
