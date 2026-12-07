"""
Build the common morphological dataset for
WL, HL, EL and TL regression.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .io import (
    load_image,
    load_mask,
    extract_anatomical_masks,
    validate_metadata,
    TARGETS,
)

from .images import (
    crop_photo,
    prepare_mask,
    prepare_photo,
    prepare_multichannel_mask,
)

from ..features.geometry import extract_geometry

from ..features.descriptors import (
    extract_efd_features,
    extract_hog_features,
)

from ..features.feature_sets import (
    BODY_PARTS,
    TARGET_PARTS,
    get_target_feature_set,
    select_features,
)


# ============================================================
# Default configuration
# ============================================================

DEFAULT_PARAMS = {
    "image_size": (224, 224),
    "margin": 0.05,
    "largest_component": False,
    "remove_background": True,
    "background": 0,
    "compute_efd": True,
    "compute_hog": True,
    "save_masks": True,
    "save_photos": True,
    "save_multichannel": True,
}


# ============================================================
# Helpers
# ============================================================

def prefix_dict(values, prefix):

    return {
        f"{prefix}_{key}": value
        for key, value in values.items()
    }


def save_array(array, path):

    path = Path(path).resolve()

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        path,
        array,
        allow_pickle=False,
    )

    return str(path)


# ============================================================
# Total length features
# ============================================================

def compute_total_length_features(
    features,
    parts=BODY_PARTS,
):

    result = {}

    measurements = [
        "feret_mm",
        "major_axis_mm",
        "projected_length_mm",
    ]

    for measurement in measurements:

        values = [
            features.get(
                f"{part}_{measurement}",
                np.nan,
            )
            for part in parts
        ]

        if np.isfinite(values).all():

            result[f"sum_{measurement}"] = float(
                np.sum(values)
            )

        else:

            result[f"sum_{measurement}"] = np.nan

    return result


# ============================================================
# Process one specimen
# ============================================================

def process_specimen(
    record,
    label_map,
    output_dir,
    sample_index,
    id_column="specimen_id",
    image_size=(224, 224),
    margin=0.05,
    largest_component=False,
    remove_background=True,
    background=0,
    compute_efd=True,
    compute_hog=True,
    save_masks=True,
    save_photos=True,
    save_multichannel=True,
    efd_params=None,
    hog_params=None,
    body_parts=BODY_PARTS,
):

    output_dir = Path(output_dir)

    specimen_id = record[id_column]

    efd_params = dict(efd_params or {})
    hog_params = dict(hog_params or {})

    result = {
        id_column: specimen_id,
        "image_path": record["image_path"],
        "mask_path": record["mask_path"],
    }

    # Preserve scale quality metadata for fold-wise cleaning.
    for column in (
        "scale_comments",
        "scale_relative_error",
        "scale_disagreement",
        "scale_uncertain",
    ):
        result[column] = record.get(column, np.nan)

    errors = []

    for target in TARGETS:

        result[target] = pd.to_numeric(
            record.get(target, np.nan),
            errors="coerce",
        )

    # --------------------------------------------------------
    # Physical scale
    # --------------------------------------------------------

    scale = pd.to_numeric(
        record["mm_per_pixel"],
        errors="coerce",
    )

    valid_scale = (
        np.isfinite(scale)
        and scale > 0
    )

    result["mm_per_pixel"] = (
        float(scale)
        if valid_scale
        else np.nan
    )

    def log_error(part, stage, error):

        errors.append({
            id_column: specimen_id,
            "part": part,
            "stage": stage,
            "error": str(error),
        })

    if not valid_scale:

        log_error(
            "all",
            "scale",
            "Invalid physical scale.",
        )

    # --------------------------------------------------------
    # Load segmentation
    # --------------------------------------------------------

    try:

        segmentation = load_mask(
            record["mask_path"]
        )

        masks = extract_anatomical_masks(
            segmentation,
            label_map,
            body_parts=body_parts,
        )

    except (ValueError, OSError, TypeError) as error:

        log_error(
            "all",
            "mask_loading",
            error,
        )

        return result, errors

    # Do not use a partial body as the complete body.
    if "body" not in label_map:

        complete_body = all(
            part in masks and masks[part].any()
            for part in body_parts
        )

        if not complete_body:
            masks.pop("body", None)

            log_error(
                "body",
                "mask_validation",
                "Missing anatomical part.",
            )

    # --------------------------------------------------------
    # Load photograph
    # --------------------------------------------------------

    image = None

    if compute_hog or save_photos:

        try:

            image = load_image(
                record["image_path"]
            )

            if image.shape[:2] != segmentation.shape:

                image = None

                raise ValueError(
                    "Image and mask dimensions differ."
                )

        except (ValueError, OSError, TypeError) as error:

            log_error(
                "all",
                "image_loading",
                error,
            )

    # --------------------------------------------------------
    # Process anatomical parts independently
    # --------------------------------------------------------

    for part, mask in masks.items():

        result[f"{part}_available"] = bool(mask.any())

        if not mask.any():

            log_error(
                part,
                "mask_validation",
                "Empty mask.",
            )

            continue

        # Geometry at original resolution
        if valid_scale:

            try:

                geometry = extract_geometry(
                    mask,
                    mm_per_pixel=scale,
                    largest_component=(
                        largest_component
                        and part != "body"
                    ),
                )

                result.update(
                    prefix_dict(
                        geometry,
                        part,
                    )
                )

            except (ValueError, RuntimeError) as error:

                log_error(
                    part,
                    "geometry",
                    error,
                )

        # EFD
        if compute_efd and part != "body":

            try:

                efd = extract_efd_features(
                    mask,
                    prefix=f"{part}_efd",
                    **efd_params,
                )

                result.update(efd)

            except (ValueError, RuntimeError) as error:

                log_error(
                    part,
                    "efd",
                    error,
                )

        # HOG
        if compute_hog and image is not None:

            try:

                cropped = crop_photo(
                    image,
                    mask,
                    margin=margin,
                    remove_background=remove_background,
                    background=background,
                )

                hog = extract_hog_features(
                    cropped,
                    prefix=f"{part}_hog",
                    **hog_params,
                )

                result.update(hog)

            except (ValueError, RuntimeError) as error:

                log_error(
                    part,
                    "hog",
                    error,
                )

        # CNN mask input
        if save_masks:

            try:

                prepared = prepare_mask(
                    mask,
                    size=image_size,
                    margin=margin,
                )

                path = (
                    output_dir
                    / "masks"
                    / part
                    / f"{sample_index:06d}.npy"
                )

                result[f"{part}_mask_file"] = save_array(
                    prepared,
                    path,
                )

            except (ValueError, RuntimeError) as error:

                log_error(
                    part,
                    "mask_preparation",
                    error,
                )

        # ResNet18 photo input
        if save_photos and image is not None:

            try:

                prepared = prepare_photo(
                    image,
                    mask,
                    size=image_size,
                    margin=margin,
                    remove_background=remove_background,
                    background=background,
                )

                path = (
                    output_dir
                    / "photos"
                    / part
                    / f"{sample_index:06d}.npy"
                )

                result[f"{part}_photo_file"] = save_array(
                    prepared,
                    path,
                )

            except (ValueError, RuntimeError) as error:

                log_error(
                    part,
                    "photo_preparation",
                    error,
                )

    # --------------------------------------------------------
    # Total length features
    # --------------------------------------------------------

    result.update(
        compute_total_length_features(
            result,
            parts=body_parts,
        )
    )

    # --------------------------------------------------------
    # Multichannel body mask
    # --------------------------------------------------------

    if save_multichannel:

        try:

            prepared = prepare_multichannel_mask(
                masks,
                parts=body_parts,
                size=image_size,
                margin=margin,
            )

            path = (
                output_dir
                / "masks"
                / "body_multichannel"
                / f"{sample_index:06d}.npy"
            )

            result["body_multichannel_mask_file"] = (
                save_array(prepared, path)
            )

        except (ValueError, KeyError, RuntimeError) as error:

            log_error(
                "body",
                "multichannel_preparation",
                error,
            )

    return result, errors


# ============================================================
# Build complete dataset
# ============================================================

def build_dataset(
    metadata,
    label_map,
    output_dir,
    id_column="specimen_id",
    verbose=True,
    **params,
):

    validate_metadata(
        metadata,
        id_column=id_column,
    )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []
    errors = []

    records = metadata.to_dict(
        orient="records"
    )

    for index, record in enumerate(records):

        result, specimen_errors = process_specimen(
            record,
            label_map=label_map,
            output_dir=output_dir,
            sample_index=index,
            id_column=id_column,
            **params,
        )

        rows.append(result)

        errors.extend(specimen_errors)

        if verbose and (
            (index + 1) % 100 == 0
            or index + 1 == len(records)
        ):

            print(
                f"Processed {index + 1}/{len(records)}"
            )

    df = pd.DataFrame(rows)

    df_errors = pd.DataFrame(
        errors,
        columns=[
            id_column,
            "part",
            "stage",
            "error",
        ],
    )

    df.to_csv(
        output_dir / "features.csv",
        index=False,
    )

    df_errors.to_csv(
        output_dir / "errors.csv",
        index=False,
    )

    return df, df_errors


# ============================================================
# Select valid samples for a target and modality
# ============================================================

def select_target_data(
    df,
    target,
    feature_set="LF",
    modality="tabular",
    visual_part=None,
    columns=None,
):

    target = target.upper()

    if target not in TARGET_PARTS:
        raise ValueError(f"Unknown target: {target}")

    if modality not in (
        "tabular",
        "mask",
        "photo",
        "multichannel",
    ):
        raise ValueError(f"Unknown modality: {modality}")

    if columns is None:

        columns = get_target_feature_set(
            target,
            feature_set,
        )

    columns = list(columns)

    required = [target] + columns

    visual_column = None

    if visual_part is None:
        visual_part = TARGET_PARTS[target]

    if modality == "mask":

        visual_column = f"{visual_part}_mask_file"

    elif modality == "photo":

        visual_column = f"{visual_part}_photo_file"

    elif modality == "multichannel":

        visual_column = "body_multichannel_mask_file"

    if visual_column is not None:
        required.append(visual_column)

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    numeric_columns = [target] + columns

    values = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy(dtype=float)

    valid = np.isfinite(values).all(axis=1)

    # Anatomical lengths must be positive.
    valid &= values[:, 0] > 0

    if visual_column is not None:

        valid &= df[visual_column].map(
            lambda path: (
                isinstance(path, str)
                and Path(path).is_file()
            )
        ).to_numpy(dtype=bool)

    selected = df.loc[valid].copy()

    return selected, columns, visual_column


# ============================================================
# Load model inputs
# ============================================================

def load_model_inputs(
    df,
    target,
    columns,
    visual_column=None,
):

    if df.empty:
        raise ValueError("No valid samples.")

    features = select_features(
        df,
        columns,
    )

    y = df[target.upper()].to_numpy(
        dtype=np.float32
    )

    if visual_column is None:
        return features, y

    visual = np.stack([
        np.load(
            path,
            allow_pickle=False,
        )
        for path in df[visual_column]
    ])

    return (visual, features), y
