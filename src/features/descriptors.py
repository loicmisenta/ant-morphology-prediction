
"""
Elliptic Fourier Descriptors (EFD) and
Histogram of Oriented Gradients (HOG).
"""

import numpy as np

from pyefd import elliptic_fourier_descriptors

from skimage.measure import find_contours, label
from skimage.feature import hog
from skimage.transform import resize
from skimage.util import img_as_float32


EFD_DEFAULT_PARAMS = {
    "order": 10,
    "normalize": True,
    "largest_component": True,
}


HOG_DEFAULT_PARAMS = {
    "image_size": (64, 64),
    "orientations": 9,
    "pixels_per_cell": (16, 16),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": False,
    "preserve_aspect_ratio": True,
}


# ============================================================
# Elliptic Fourier Descriptors
# ============================================================

def extract_efd(
    mask,
    order=10,
    normalize=True,
    largest_component=True,
):

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Expected a 2D binary mask.")

    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError("Expected a binary mask.")

    if order < 1:
        raise ValueError("EFD order must be positive.")

    binary = mask.astype(bool)

    if not binary.any():
        raise ValueError("Empty mask.")

    # Keep largest connected component
    if largest_component:

        components = label(
            binary,
            connectivity=2,
        )

        sizes = np.bincount(
            components.ravel()
        )[1:]

        largest_label = sizes.argmax() + 1

        binary = components == largest_label

    # Padding ensures closed contours at image borders
    padded = np.pad(
        binary.astype(float),
        pad_width=1,
        mode="constant",
        constant_values=0,
    )

    contours = find_contours(
        padded,
        level=0.5,
    )

    if not contours:
        raise ValueError("No valid contour found.")

    # Select the outer contour with largest enclosed area
    def contour_area(contour):

        x = contour[:, 1]
        y = contour[:, 0]

        return 0.5 * abs(
            np.dot(x, np.roll(y, 1))
            - np.dot(y, np.roll(x, 1))
        )

    contour = max(
        contours,
        key=contour_area,
    )

    # Convert (row, col) to (x, y)
    contour = contour[:, ::-1] - 1

    # Remove consecutive duplicate points
    keep = np.concatenate([
        [True],
        np.any(
            np.diff(contour, axis=0) != 0,
            axis=1,
        ),
    ])

    contour = contour[keep]

    if len(np.unique(contour, axis=0)) < 3:
        raise ValueError("Contour is too small.")

    # Ensure closed contour
    if not np.array_equal(contour[0], contour[-1]):

        contour = np.vstack([
            contour,
            contour[0],
        ])

    coefficients = elliptic_fourier_descriptors(
        contour,
        order=order,
        normalize=normalize,
    )

    coefficients = coefficients.flatten()

    # Remove the first three constant normalized coefficients
    if normalize:
        coefficients = coefficients[3:]

    if not np.isfinite(coefficients).all():
        raise ValueError("Invalid EFD coefficients.")

    return coefficients.astype(np.float32)


# ============================================================
# Image preparation for HOG
# ============================================================

def prepare_hog_image(
    image,
    image_size=(64, 64),
    preserve_aspect_ratio=True,
):

    image = np.asarray(image)

    if image.ndim not in (2, 3):
        raise ValueError("Expected a grayscale or RGB image.")

    image = img_as_float32(image)

    if not np.isfinite(image).all():
        raise ValueError("Invalid image values.")

    if image.min() < 0 or image.max() > 1:
        raise ValueError("Image values must be in [0, 1].")

    # Convert RGB image to grayscale
    if image.ndim == 3:

        if image.shape[-1] != 3:
            raise ValueError("Expected three RGB channels.")

        # Use the scikit-image weights with fixed float32 operation order.
        # BLAS-dependent rounding can move gradients across HOG bin edges.
        red, green, blue = np.moveaxis(image, -1, 0)
        image = (red * np.float32(0.2125) + green * np.float32(0.7154)
                 + blue * np.float32(0.0721))

    target_h, target_w = image_size

    if target_h < 1 or target_w < 1:
        raise ValueError("Invalid target image size.")

    # Direct resizing
    if not preserve_aspect_ratio:

        return resize(
            image,
            image_size,
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)

    # Resize while preserving aspect ratio
    height, width = image.shape

    scale = min(
        target_h / height,
        target_w / width,
    )

    new_h = max(1, round(height * scale))
    new_w = max(1, round(width * scale))

    resized = resize(
        image,
        (new_h, new_w),
        anti_aliasing=True,
        preserve_range=True,
    )

    # Center image with zero padding
    output = np.zeros(
        image_size,
        dtype=np.float32,
    )

    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2

    output[
        top:top + new_h,
        left:left + new_w,
    ] = resized

    return output


# ============================================================
# Histogram of Oriented Gradients
# ============================================================

def extract_hog(
    image,
    image_size=(64, 64),
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    transform_sqrt=False,
    preserve_aspect_ratio=True,
):

    image = prepare_hog_image(
        image,
        image_size=image_size,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )

    coefficients = hog(
        image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        transform_sqrt=transform_sqrt,
        visualize=False,
        feature_vector=True,
    )

    if not np.isfinite(coefficients).all():
        raise ValueError("Invalid HOG coefficients.")

    return coefficients.astype(np.float32)


# ============================================================
# Descriptor naming
# ============================================================

def descriptor_to_dict(vector, prefix):

    vector = np.asarray(vector).reshape(-1)

    return {
        f"{prefix}_{i:03d}": float(value)
        for i, value in enumerate(vector)
    }


def extract_efd_features(mask, prefix="efd", **params):

    vector = extract_efd(
        mask,
        **params,
    )

    return descriptor_to_dict(
        vector,
        prefix,
    )


def extract_hog_features(image, prefix="hog", **params):

    vector = extract_hog(
        image,
        **params,
    )

    return descriptor_to_dict(
        vector,
        prefix,
    )
