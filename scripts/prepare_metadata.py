"""Historical WL eligibility and split construction, ported from preprocessing_wl.ipynb.

Only the geometry and image validation needed for eligibility are computed here.
Temporary legacy thumbnail files are not saved: the unified pipeline creates its own arrays.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.measure import regionprops
from sklearn.model_selection import KFold, train_test_split

SEED = 42
EXPECTED = {"development": 2804, "test": 702}


def unique(frame, key, source):
    values = frame[key]
    if values.isna().any() or values.astype(str).str.strip().eq("").any() or not values.is_unique:
        raise ValueError(f"Missing, blank or duplicate {key} in {source}")


def inventory(folder, extension, column):
    paths = sorted(folder.rglob(f"*{extension}"))
    if not paths:
        raise FileNotFoundError(f"No {extension} files in {folder}")
    frame = pd.DataFrame({"image_stem": [p.stem for p in paths], column: [str(p.resolve()) for p in paths]})
    unique(frame, "image_stem", folder)
    return frame


def source_table(rdata, images, scales_dir, annotations_file):
    import pyreadr

    r = pyreadr.read_r(str(rdata))
    measurements = r["mor_dig"].reset_index(drop=True)
    ids = r["ant"]["ant"].reset_index(drop=True).astype("string").str.strip()
    species = r["spe"]["spe"].reset_index(drop=True)
    if len({len(measurements), len(ids), len(species)}) != 1:
        raise ValueError("Misaligned ant, spe and mor_dig tables")
    table = pd.DataFrame({"specimen_id": ids, "species": species,
                          "WL_mm": pd.to_numeric(measurements["WL"], errors="coerce")})
    unique(table, "specimen_id", rdata)
    table["image_stem"] = table.specimen_id + "_p_1"
    photos = inventory(images / "original", ".jpg", "image_path")
    masks = inventory(images / "mask", ".png", "mask_path")
    files = sorted(scales_dir.glob("scale_results_*.csv"))
    if not files:
        raise FileNotFoundError(f"No scale_results_*.csv in {scales_dir}")
    scales = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in files], ignore_index=True)
    scales["image_stem"] = scales["image"].astype("string").str.strip().str.replace(r"\.[^.]+$", "", regex=True)
    unique(scales, "image_stem", scales_dir)
    scales = scales.rename(columns={"number": "scale_number", "unit": "scale_unit", "bar_px": "bar_px_auto",
                                     "mm_per_px": "mm_per_px_auto", "comments": "scale_comments"})
    for frame in (photos, masks, scales[["image_stem", "scale_number", "scale_unit", "bar_px_auto", "mm_per_px_auto", "scale_comments"]]):
        table = table.merge(frame, on="image_stem", how="left", validate="one_to_one")
    annotations = pd.read_csv(annotations_file, sep=r"\s+", index_col=0)
    annotations.index.name = "image_filename"
    annotations = annotations.reset_index()
    annotations["image_stem"] = annotations["image_filename"].str.replace(r"\.[^.]+$", "", regex=True)
    unique(annotations, "image_stem", annotations_file)
    bar = np.hypot(annotations.X2_scale - annotations.X1_scale, annotations.Y2_scale - annotations.Y1_scale)
    valid = np.isfinite(annotations.scale) & annotations.scale.gt(0) & np.isfinite(bar) & bar.gt(0)
    annotations["mm_per_px_manual"] = annotations.scale / bar.where(valid)
    table = table.merge(annotations[["image_stem", "mm_per_px_manual"]], on="image_stem", how="left", validate="one_to_one")
    auto = pd.to_numeric(table.mm_per_px_auto, errors="coerce")
    table["scale_valid"] = np.isfinite(auto) & auto.gt(0)
    table["mm_per_px"] = auto.where(table.scale_valid)
    table["target_valid"] = np.isfinite(table.WL_mm) & table.WL_mm.gt(0)
    return table


def inspect_pair(record):
    specimen, image_path, mask_path, scale = record
    out = {"specimen_id": specimen, "visual_issue": None, "features_complete": False}
    try:
        if pd.isna(image_path) or pd.isna(mask_path):
            raise ValueError("missing photo or mask")
        with Image.open(mask_path) as image:
            labels = np.array(image)
        if labels.ndim != 2:
            raise ValueError("the mask must contain a single layer of class labels")
        thorax = labels == 2
        ys, xs = np.nonzero(thorax)
        if not len(ys):
            raise ValueError("the thorax class is absent from the mask")
        top, bottom, left, right = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        height, width = bottom - top, right - left
        props = regionprops(thorax[top:bottom, left:right].astype(np.uint8))[0]
        pixels = np.column_stack((ys, xs)).astype(float)
        centered = pixels - pixels.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        projection = centered @ axes[:, -1]
        # Same decoding and crop/pad operations as the historical notebook, without disk writes.
        py, px = int(np.ceil(height * .12)), int(np.ceil(width * .12))
        box = (max(0, left-px), max(0, top-py), min(labels.shape[1], right+px), min(labels.shape[0], bottom+py))
        x0, y0, x1, y1 = box
        crop_mask = thorax[y0:y1, x0:x1]
        with Image.open(image_path) as source:
            if source.size != labels.shape[::-1]:
                raise ValueError("size mismatch between the photo and mask")
            rgb = np.array(source.crop(box).convert("RGB"))
        rgb[~crop_mask] = 255
        ImageOps.pad(Image.fromarray(rgb), (224, 224), Image.Resampling.LANCZOS, color="white")
        ImageOps.pad(Image.fromarray(crop_mask.astype(np.uint8)*255), (224, 224), Image.Resampling.NEAREST, color=0)
        ratio = props.minor_axis_length / props.major_axis_length if props.major_axis_length else np.nan
        lf = [props.feret_diameter_max*scale, props.major_axis_length*scale, width*scale,
              np.ptp(projection)*scale, props.minor_axis_length*scale,
              np.sqrt(props.area*scale**2), ratio, props.solidity, props.extent, props.perimeter*scale]
        out["features_complete"] = bool(np.isfinite(lf).all())
    except (OSError, ValueError) as exc:
        out["visual_issue"] = str(exc)
    return out


def make_partitions(eligible_ids):
    dev, test = train_test_split(sorted(eligible_ids), test_size=.20, random_state=SEED)
    dev = sorted(dev)
    partitions = pd.DataFrame({"specimen_id": dev, "split": "development"})
    partitions["validation_fold"] = pd.Series(pd.NA, index=partitions.index, dtype="Int64")
    for fold, (_, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(dev), 1):
        partitions.loc[val, "validation_fold"] = fold
    return pd.concat([partitions, pd.DataFrame({"specimen_id": sorted(test), "split": "test",
                    "validation_fold": pd.Series(pd.NA, index=range(len(test)), dtype="Int64")})], ignore_index=True)


def canonical_splits(frame):
    unique(frame, "specimen_id", "partitions")
    frame = frame.copy()
    frame["specimen_id"] = frame.specimen_id.astype(str).str.strip()
    unique(frame, "specimen_id", "partitions")
    if not frame.split.isin(["development", "test"]).all():
        raise ValueError("Unknown split")
    dev = frame.split.eq("development")
    if "validation_fold" in frame:
        fold = pd.to_numeric(frame.validation_fold, errors="raise") - 1
    else:
        fold = pd.to_numeric(frame.fold, errors="raise")
    if set(fold[dev]) != set(range(5)):
        raise ValueError("Invalid development folds")
    frame["fold"] = fold.where(dev, -1).astype(int)
    return frame[["specimen_id", "split", "fold"]].sort_values("specimen_id").reset_index(drop=True)


def verify_partitions(partitions, references):
    actual = canonical_splits(partitions)
    if actual.split.value_counts().to_dict() != EXPECTED:
        raise RuntimeError(f"Historical cohort size mismatch: {actual.split.value_counts().to_dict()} (expected {EXPECTED})")
    for path in references:
        ref = canonical_splits(pd.read_csv(path, dtype={"specimen_id": str}))
        try:
            pd.testing.assert_frame_equal(actual, ref)
        except AssertionError as exc:
            raise RuntimeError(f"Reconstructed IDs/splits/folds differ from {path}; do not replace the archived dataset.") from exc
        print(f"Historical IDs, splits and folds match {path}", flush=True)
    if not references:
        print("WARNING: historical counts match, but no archived split file was supplied; exact identity is unverified.", flush=True)


def build_metadata(rdata, images, scales, annotations, workers, references):
    table = source_table(rdata, images, scales, annotations)
    records = table[["specimen_id", "image_path", "mask_path", "mm_per_px"]].itertuples(index=False, name=None)
    print(f"Checking historical WL eligibility for {len(table)} reference specimens", flush=True)
    def collect(iterator):
        rows = []
        for i, result in enumerate(iterator, 1):
            rows.append(result)
            if i % 100 == 0 or i == len(table):
                print(f"Eligibility: {i}/{len(table)}", flush=True)
        return rows
    if workers == 1:
        rows = collect(map(inspect_pair, records))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            rows = collect(pool.map(inspect_pair, records, chunksize=4))
    table = table.merge(pd.DataFrame(rows), on="specimen_id", validate="one_to_one")
    table["visual_ready"] = table.visual_issue.isna()
    table["eligible"] = table[["target_valid", "scale_valid", "visual_ready", "features_complete"]].all(axis=1)
    partitions = make_partitions(table.loc[table.eligible, "specimen_id"])
    verify_partitions(partitions, references)
    return table, partitions
