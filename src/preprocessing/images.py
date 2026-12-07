"""
Cropping, background neutralization, resizing
and padding for anatomical masks and photographs.
"""

import numpy as np

from PIL import Image


# ============================================================
# Bounding box
# ============================================================

def get_bbox(mask, margin=0.05):

    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 2:
        raise ValueError("Expected a 2D mask.")

    if margin < 0:
        raise ValueError("Margin must be non-negative.")

    rows, cols = np.where(mask)

    if len(rows) == 0:
        raise ValueError("Empty mask.")

    y0 = int(rows.min())
    y1 = int(rows.max()) + 1

    x0 = int(cols.min())
    x1 = int(cols.max()) + 1

    pad_y = int(np.ceil((y1 - y0) * margin))
    pad_x = int(np.ceil((x1 - x0) * margin))

    height, width = mask.shape

    return (
        max(0, y0 - pad_y),
        min(height, y1 + pad_y),
        max(0, x0 - pad_x),
        min(width, x1 + pad_x),
    )


def crop(array, bbox):

    y0, y1, x0, x1 = bbox

    return array[y0:y1, x0:x1].copy()


# ============================================================
# Background neutralization
# ============================================================

def neutralize_background(
    image,
    mask,
    background=0,
):

    image = np.asarray(image)
    mask = np.asarray(mask, dtype=bool)

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions differ.")

    output = image.copy()

    output[~mask] = background

    return output


# ============================================================
# Resize and pad
# ============================================================

def resize_and_pad(
    array,
    size=(224, 224),
    is_mask=False,
    background=0,
):

    array = np.asarray(array)

    height, width = array.shape[:2]

    target_h, target_w = size

    if min(height, width, target_h, target_w) < 1:
        raise ValueError("Invalid image dimensions.")

    scale = min(
        target_h / height,
        target_w / width,
    )

    new_h = max(1, round(height * scale))
    new_w = max(1, round(width * scale))

    interpolation = (
        Image.Resampling.NEAREST
        if is_mask
        else Image.Resampling.BILINEAR
    )

    resized = np.asarray(
        Image.fromarray(
            array.astype(np.uint8)
        ).resize(
            (new_w, new_h),
            resample=interpolation,
        )
    )

    output_shape = (
        target_h,
        target_w,
    ) + array.shape[2:]

    output = np.empty(
        output_shape,
        dtype=np.uint8,
    )

    output[...] = background

    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2

    output[
        top:top + new_h,
        left:left + new_w,
    ] = resized

    if is_mask:
        output = (output > 0).astype(np.uint8)

        if not output.any():
            raise ValueError("Mask vanished during resizing.")

    return output


# ============================================================
# Prepare binary mask for MaskCNN
# ============================================================

def prepare_mask(
    mask,
    size=(224, 224),
    margin=0.05,
):

    mask = (np.asarray(mask) > 0).astype(np.uint8)

    bbox = get_bbox(
        mask,
        margin=margin,
    )

    mask = crop(mask, bbox)

    mask = resize_and_pad(
        mask,
        size=size,
        is_mask=True,
    )

    # (1, H, W)
    return mask[None, ...]


# ============================================================
# Crop anatomical photo
# ============================================================

def crop_photo(
    image,
    mask,
    margin=0.05,
    remove_background=True,
    background=0,
):

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions differ.")

    bbox = get_bbox(
        mask,
        margin=margin,
    )

    cropped_image = crop(image, bbox)
    cropped_mask = crop(mask, bbox)

    if remove_background:

        cropped_image = neutralize_background(
            cropped_image,
            cropped_mask,
            background=background,
        )

    return cropped_image


# ============================================================
# Prepare RGB photo for ResNet18
# ============================================================

def prepare_photo(
    image,
    mask,
    size=(224, 224),
    margin=0.05,
    remove_background=True,
    background=0,
):

    image = crop_photo(
        image,
        mask,
        margin=margin,
        remove_background=remove_background,
        background=background,
    )

    image = resize_and_pad(
        image,
        size=size,
        background=background,
    )

    # (H, W, 3) -> (3, H, W)
    return image.transpose(2, 0, 1)


# ============================================================
# Prepare multichannel mask for total length
# ============================================================

def prepare_multichannel_mask(
    masks,
    parts=("head", "thorax", "abdomen"),
    size=(224, 224),
    margin=0.05,
):

    selected = [
        np.asarray(masks[part], dtype=bool)
        for part in parts
    ]

    if not all(mask.any() for mask in selected):
        raise ValueError("Missing anatomical part.")

    combined = np.logical_or.reduce(selected)

    # Common bounding box preserves relative positions.
    bbox = get_bbox(
        combined,
        margin=margin,
    )

    channels = []

    for mask in selected:

        cropped = crop(
            mask.astype(np.uint8),
            bbox,
        )

        channel = resize_and_pad(
            cropped,
            size=size,
            is_mask=True,
        )

        channels.append(channel)

    return np.stack(
        channels,
        axis=0,
    )
