"""
Dataset loading and physical scale utilities.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image


TARGETS = ["WL", "HL", "EL", "TL"]


# ============================================================
# Metadata
# ============================================================

def load_table(path, table_name=None):

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix in (".rdata", ".rda", ".rds"):

        import pyreadr

        tables = pyreadr.read_r(str(path))

        if table_name is not None:
            return tables[table_name]

        if len(tables) != 1:
            raise ValueError(
                f"Select a table among {list(tables)}"
            )

        return next(iter(tables.values()))

    raise ValueError(f"Unsupported format: {suffix}")


# ============================================================
# Images and segmentation masks
# ============================================================

def load_image(path):

    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def load_mask(path):

    with Image.open(path) as image:
        mask = np.array(image)

    if mask.ndim != 2:
        raise ValueError(
            "Expected a segmentation mask with integer labels."
        )

    return mask


def extract_part_mask(segmentation, labels):

    if np.isscalar(labels):
        labels = [labels]

    return np.isin(
        segmentation,
        list(labels),
    ).astype(np.uint8)


def extract_anatomical_masks(
    segmentation,
    label_map,
    body_parts=("head", "thorax", "abdomen"),
):

    masks = {
        part: extract_part_mask(segmentation, labels)
        for part, labels in label_map.items()
        if part != "body"
    }

    if "body" in label_map:

        masks["body"] = extract_part_mask(
            segmentation,
            label_map["body"],
        )

    elif all(part in masks for part in body_parts):

        masks["body"] = np.logical_or.reduce([
            masks[part]
            for part in body_parts
        ]).astype(np.uint8)

    return masks


# ============================================================
# Physical scale
# ============================================================

def compute_mm_per_pixel(
    scale_length_px,
    scale_value,
    unit="mm",
):

    unit = unit.lower().replace("μ", "µ")

    conversion = {
        "mm": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "um": 0.001,
        "µm": 0.001,
        "nm": 0.000001,
    }

    if unit not in conversion:
        raise ValueError(f"Unknown unit: {unit}")

    scale_length_px = float(scale_length_px)
    scale_value = float(scale_value)

    if (
        not np.isfinite(scale_length_px)
        or not np.isfinite(scale_value)
        or scale_length_px <= 0
        or scale_value <= 0
    ):
        raise ValueError("Invalid scale bar.")

    return (
        scale_value
        * conversion[unit]
        / scale_length_px
    )


def pixels_to_mm(length_px, mm_per_pixel):

    return np.asarray(length_px) * mm_per_pixel


def pixels2_to_mm2(area_px, mm_per_pixel):

    return np.asarray(area_px) * mm_per_pixel ** 2


# ============================================================
# Metadata assembly
# ============================================================

def merge_tables(
    measurements,
    scales,
    paths,
    id_column="specimen_id",
):

    merged = measurements.merge(
        scales,
        on=id_column,
        how="left",
        validate="one_to_one",
    )

    merged = merged.merge(
        paths,
        on=id_column,
        how="left",
        validate="one_to_one",
    )

    return merged


def validate_metadata(
    df,
    id_column="specimen_id",
):

    required = [
        id_column,
        "image_path",
        "mask_path",
        "mm_per_pixel",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[id_column].isna().any():
        raise ValueError("Missing specimen IDs.")

    if df[id_column].duplicated().any():
        raise ValueError("Duplicate specimen IDs.")

    return True
