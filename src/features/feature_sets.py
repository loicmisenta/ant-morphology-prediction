
"""
Feature sets for morphological regression.
"""

import numpy as np


# ============================================================
# Basic feature sets
# ============================================================

SIZES = [
    "major_axis_mm",
    "minor_axis_mm",
]


L = [
    "feret_mm",
    "major_axis_mm",
    "width_mm",
    "projected_length_mm",
    "minor_axis_mm",
]


SHAPE = [
    "sqrt_area_mm",
    "axis_ratio",
    "solidity",
    "extent",
    "perimeter_mm",
]


LF = L + SHAPE


EXTRA = [
    "projected_robust_mm",
    "height_mm",
    "area_mm2",
    "eccentricity",
]


QUALITY = [
    "n_components",
    "largest_component_fraction",
]


ALL_GEOMETRY = LF + EXTRA


ALL_GEOMETRY_QUALITY = (
    ALL_GEOMETRY + QUALITY
)


# ============================================================
# Descriptor feature names
# ============================================================

def get_efd_columns(
    order=10,
    normalize=True,
    prefix="efd",
):

    n_features = 4 * order

    if normalize:
        n_features -= 3

    return [
        f"{prefix}_{i:03d}"
        for i in range(n_features)
    ]


def get_hog_columns(
    image_size=(64, 64),
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    prefix="hog",
):

    height, width = image_size

    cell_h, cell_w = pixels_per_cell

    block_h, block_w = cells_per_block

    n_cells_h = height // cell_h
    n_cells_w = width // cell_w

    n_blocks_h = n_cells_h - block_h + 1
    n_blocks_w = n_cells_w - block_w + 1

    if n_blocks_h < 1 or n_blocks_w < 1:
        raise ValueError(
            "HOG blocks are larger than the image."
        )

    n_features = (
        n_blocks_h
        * n_blocks_w
        * block_h
        * block_w
        * orientations
    )

    return [
        f"{prefix}_{i:03d}"
        for i in range(n_features)
    ]


# Default descriptor columns
EFD = get_efd_columns()

HOG = get_hog_columns()


# ============================================================
# Combined feature sets
# ============================================================

FEATURE_SETS = {

    # Geometry only
    "SIZES": SIZES,
    "L": L,
    "LF": LF,
    "SHAPE": SHAPE,
    "ALL_GEOMETRY": ALL_GEOMETRY,
    "ALL_GEOMETRY_QUALITY": ALL_GEOMETRY_QUALITY,

    # EFD
    "EFD": EFD,
    "EFD_SIZES": EFD + SIZES,
    "EFD_L": EFD + L,
    "EFD_LF": EFD + LF,

    # HOG
    "HOG": HOG,
    "HOG_SIZES": HOG + SIZES,
    "HOG_L": HOG + L,
    "HOG_LF": HOG + LF,

    # Combined visual descriptors
    "EFD_HOG": EFD + HOG,
    "EFD_HOG_SIZES": EFD + HOG + SIZES,
    "EFD_HOG_LF": EFD + HOG + LF,

    # Individual length features
    "FERET": ["feret_mm"],
    "MAJOR_AXIS": ["major_axis_mm"],
    "MINOR_AXIS": ["minor_axis_mm"],
    "WIDTH": ["width_mm"],
    "PROJECTED": ["projected_length_mm"],
    "PROJECTED_ROBUST": ["projected_robust_mm"],
}


# ============================================================
# Anatomical parts
# ============================================================

BODY_PARTS = (
    "head",
    "thorax",
    "abdomen",
)


TARGET_PARTS = {
    "WL": "thorax",
    "HL": "head",
    "EL": "eye",
    "TL": "body",
}


def prefix_features(columns, prefix):

    return [
        f"{prefix}_{column}"
        for column in columns
    ]


# ============================================================
# Total length feature sets
# ============================================================

TL_PARTS_SIZES = [
    feature
    for part in BODY_PARTS
    for feature in prefix_features(SIZES, part)
]


TL_PARTS_L = [
    feature
    for part in BODY_PARTS
    for feature in prefix_features(L, part)
]


TL_PARTS_LF = [
    feature
    for part in BODY_PARTS
    for feature in prefix_features(LF, part)
]


TL_BODY_SIZES = prefix_features(
    SIZES,
    "body",
)


TL_BODY_L = prefix_features(
    L,
    "body",
)


TL_BODY_LF = prefix_features(
    LF,
    "body",
)


TL_SUM_FEATURES = [
    "sum_feret_mm",
    "sum_major_axis_mm",
    "sum_projected_length_mm",
]


TL_SUM_FERET = [
    f"{part}_feret_mm"
    for part in BODY_PARTS
]


TL_SUM_MAJOR = [
    f"{part}_major_axis_mm"
    for part in BODY_PARTS
]


TL_SUM_PROJECTED = [
    f"{part}_projected_length_mm"
    for part in BODY_PARTS
]


FEATURE_SETS.update({

    "TL_PARTS_SIZES": TL_PARTS_SIZES,

    "TL_PARTS_L": TL_PARTS_L,

    "TL_PARTS_LF": TL_PARTS_LF,

    "TL_BODY_SIZES": TL_BODY_SIZES,

    "TL_BODY_L": TL_BODY_L,

    "TL_BODY_LF": TL_BODY_LF,

    "TL_SIZES": (
        TL_PARTS_SIZES
        + TL_BODY_SIZES
    ),

    "TL_L": (
        TL_PARTS_L
        + TL_BODY_L
        + TL_SUM_FEATURES
    ),

    "TL_LF": (
        TL_PARTS_LF
        + TL_BODY_LF
        + TL_SUM_FEATURES
    ),

    "TL_SUM_FERET": TL_SUM_FERET,

    "TL_SUM_MAJOR": TL_SUM_MAJOR,

    "TL_SUM_PROJECTED": TL_SUM_PROJECTED,

    "TL_BODY_FERET": ["body_feret_mm"],

    "TL_SUM_FEATURES": TL_SUM_FEATURES,
})


# ============================================================
# Retrieve feature names
# ============================================================

# Extension: historical head HOG uses a 128x128 original-photo bounding box.
# The EL/HL training path adds the "head_" prefix.
PHOTO_HOG = [f"photo_hog_{i:04d}" for i in range(1764)]
TL_PART_EFD = [c for part in BODY_PARTS for c in prefix_features(EFD, part)]
TL_BODY_HOG = prefix_features(HOG, "body")
FEATURE_SETS.update({
    "PHOTO_HOG": PHOTO_HOG,
    "PHOTO_HOG_LF": PHOTO_HOG + LF,
    "TL_HOG": TL_BODY_HOG,
    "TL_HOG_LF": TL_BODY_HOG + FEATURE_SETS["TL_LF"],
    "TL_EFD_LF": TL_PART_EFD + FEATURE_SETS["TL_LF"],
    "TL_EFD_HOG_LF": TL_PART_EFD + TL_BODY_HOG + FEATURE_SETS["TL_LF"],
})


def get_feature_set(name, prefix=None):

    name = name.upper().replace("+", "_").replace(" ", "")

    if name not in FEATURE_SETS:

        raise ValueError(
            f"Unknown feature set: {name}. "
            f"Available sets: {list(FEATURE_SETS)}"
        )

    columns = list(FEATURE_SETS[name])

    if prefix is not None:

        columns = prefix_features(
            columns,
            prefix,
        )

    return columns


def get_target_feature_set(target, name):

    target = target.upper()
    name = name.upper()

    if target not in TARGET_PARTS:
        raise ValueError(f"Unknown target: {target}")

    if target == "TL":

        if not name.startswith("TL_"):
            name = f"TL_{name}"

        return get_feature_set(name)

    return get_feature_set(
        name,
        prefix=TARGET_PARTS[target],
    )


# ============================================================
# Custom feature sets
# ============================================================

def combine_feature_sets(*sets):

    columns = []

    for feature_set in sets:

        if isinstance(feature_set, str):

            feature_set = get_feature_set(
                feature_set
            )

        columns.extend(feature_set)

    # Remove duplicates while preserving order
    return list(dict.fromkeys(columns))


# ============================================================
# Feature validation
# ============================================================

def validate_features(df, columns):

    if not df.columns.is_unique:
        raise ValueError("Duplicate DataFrame columns.")

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing features: {missing}"
        )

    return True


# ============================================================
# Build feature matrix
# ============================================================

def select_features(
    df,
    feature_set,
    prefix=None,
    dtype=np.float32,
    as_numpy=True,
    allow_nan=False,
):

    if isinstance(feature_set, str):

        columns = get_feature_set(
            feature_set,
            prefix=prefix,
        )

    else:

        columns = list(feature_set)

        if prefix is not None:

            columns = prefix_features(
                columns,
                prefix,
            )

    validate_features(
        df,
        columns,
    )

    selected = df.loc[:, columns].astype(dtype)

    values = selected.to_numpy()

    if np.isinf(values).any():
        raise ValueError("Features contain infinite values.")

    if not allow_nan and np.isnan(values).any():
        raise ValueError("Features contain missing values.")

    if as_numpy:
        return values

    return selected


# ============================================================
# Available feature sets
# ============================================================

def list_feature_sets():

    return {
        name: len(columns)
        for name, columns in FEATURE_SETS.items()
    }
