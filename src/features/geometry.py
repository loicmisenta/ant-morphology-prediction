
"""
Geometric and morphological feature extraction
from binary segmentation masks.
"""

import numpy as np

from skimage.measure import regionprops, label


# ============================================================
# Main feature extraction
# ============================================================

def extract_geometry(
    mask,
    mm_per_pixel,
    largest_component=False,
):

    mask = np.asarray(mask)

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    if mask.ndim != 2:
        raise ValueError("Expected a 2D binary mask.")

    if not (
        np.isin(mask, [0, 1]).all()
        or np.isin(mask, [0, 255]).all()
    ):
        raise ValueError("Expected a binary mask.")

    scale = float(mm_per_pixel)

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid physical scale.")

    binary = mask.astype(bool)

    # --------------------------------------------------------
    # Connected components
    # --------------------------------------------------------

    components = label(
        binary,
        connectivity=2,
    )

    sizes = np.bincount(
        components.ravel()
    )[1:]

    if sizes.size == 0:
        raise ValueError("Empty mask.")

    n_components = len(sizes)

    largest_fraction = float(
        sizes.max() / sizes.sum()
    )

    if largest_component:

        largest_label = sizes.argmax() + 1

        binary = components == largest_label

    # --------------------------------------------------------
    # Region properties
    # --------------------------------------------------------

    region = regionprops(
        binary.astype(np.uint8)
    )[0]

    area = float(region.area)

    major = float(region.axis_major_length)

    minor = float(region.axis_minor_length)

    feret = float(region.feret_diameter_max)

    perimeter = float(region.perimeter)

    # Bounding box
    min_row, min_col, max_row, max_col = region.bbox

    width = max_col - min_col

    height = max_row - min_row

    # --------------------------------------------------------
    # Principal axis and projected length
    # --------------------------------------------------------

    coords = region.coords.astype(float)

    centered = coords - coords.mean(axis=0)

    covariance = centered.T @ centered

    _, eigenvectors = np.linalg.eigh(covariance)

    principal_axis = eigenvectors[:, -1]

    projected = centered @ principal_axis

    projected_length = float(
        np.ptp(projected)
    )

    # Robust projected length
    q01, q99 = np.percentile(
        projected,
        [1, 99],
    )

    projected_robust = float(q99 - q01)

    # --------------------------------------------------------
    # Shape descriptors
    # --------------------------------------------------------

    axis_ratio = (
        minor / major
        if major > 0
        else 0.0
    )

    solidity = float(region.solidity)

    extent = float(region.extent)

    eccentricity = float(region.eccentricity)

    # --------------------------------------------------------
    # Conversion to physical units
    # --------------------------------------------------------

    features = {

        # Length features
        "feret_mm": feret * scale,
        "major_axis_mm": major * scale,
        "width_mm": width * scale,
        "projected_length_mm": projected_length * scale,
        "minor_axis_mm": minor * scale,

        # Additional morphological features
        "sqrt_area_mm": np.sqrt(area) * scale,
        "axis_ratio": axis_ratio,
        "solidity": solidity,
        "extent": extent,
        "perimeter_mm": perimeter * scale,

        # Additional geometric descriptors
        "projected_robust_mm": projected_robust * scale,
        "height_mm": height * scale,
        "area_mm2": area * scale ** 2,
        "eccentricity": eccentricity,

        # Mask quality indicators
        "n_components": n_components,
        "largest_component_fraction": largest_fraction,
    }

    return features
