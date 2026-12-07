"""
Common train, validation and test splits.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
)


SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.20
VALIDATION_FRACTION = 0.15


# ============================================================
# Create common splits
# ============================================================

def create_splits(
    specimen_ids,
    test_size=TEST_SIZE,
    n_splits=N_SPLITS,
    random_state=SEED,
    id_column="specimen_id",
):

    ids = pd.Series(specimen_ids)

    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Invalid or duplicate specimen IDs.")

    ids = np.array(sorted(ids.astype(str)))

    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate normalized IDs.")

    development_ids, test_ids = train_test_split(
        ids,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    splitter = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    rows = []

    for fold, (_, val_idx) in enumerate(
        splitter.split(development_ids)
    ):

        for specimen_id in development_ids[val_idx]:

            rows.append({
                id_column: specimen_id,
                "split": "development",
                "fold": fold,
            })

    for specimen_id in test_ids:

        rows.append({
            id_column: specimen_id,
            "split": "test",
            "fold": -1,
        })

    return pd.DataFrame(rows).sort_values(
        id_column
    ).reset_index(drop=True)


# ============================================================
# Split persistence
# ============================================================

def save_splits(splits, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    splits.to_csv(path, index=False)


def load_splits(path, id_column="specimen_id"):

    splits = pd.read_csv(
        path,
        dtype={id_column: str},
    )

    validate_splits(splits, id_column)

    return splits


def validate_splits(
    splits,
    id_column="specimen_id",
):

    required = {id_column, "split", "fold"}

    if not required.issubset(splits.columns):
        raise ValueError("Invalid split table.")

    ids = splits[id_column]

    if ids.isna().any() or ids.astype(str).duplicated().any():
        raise ValueError("Invalid or duplicate IDs.")

    if not splits["split"].isin(
        ["development", "test"]
    ).all():
        raise ValueError("Unknown split.")

    development = splits["split"] == "development"
    test = splits["split"] == "test"

    if not development.any() or not test.any():
        raise ValueError("Missing development or test samples.")

    folds = pd.to_numeric(
        splits["fold"], errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(folds).all():
        raise ValueError("Invalid fold values.")

    if not np.equal(folds, np.floor(folds)).all():
        raise ValueError("Fold values must be integers.")

    if (
        (folds[development] < 0).any()
        or (folds[test] != -1).any()
    ):
        raise ValueError("Invalid fold assignment.")

    if len(np.unique(folds[development])) < 2:
        raise ValueError("At least two folds are required.")

    return True


# ============================================================
# Attach splits to a feature table
# ============================================================

def attach_splits(
    df,
    splits,
    id_column="specimen_id",
):

    validate_splits(splits, id_column)

    df = df.copy()
    splits = splits.copy()

    df[id_column] = df[id_column].astype(str)
    splits[id_column] = splits[id_column].astype(str)

    if df[id_column].duplicated().any():
        raise ValueError("Duplicate specimen IDs.")

    df = df.drop(
        columns=["split", "fold"],
        errors="ignore",
    )

    merged = df.merge(
        splits[[id_column, "split", "fold"]],
        on=id_column,
        how="left",
        validate="one_to_one",
    )

    if merged["split"].isna().any():
        raise ValueError("Some specimens have no split.")

    merged["fold"] = merged["fold"].astype(int)

    return merged


# ============================================================
# Inner validation split for neural networks
# ============================================================

def get_inner_validation_ids(
    train_ids,
    validation_fraction=VALIDATION_FRACTION,
    random_state=SEED,
):

    train_ids = np.array(
        sorted(set(map(str, train_ids)))
    )

    _, val_ids = train_test_split(
        train_ids,
        test_size=validation_fraction,
        random_state=random_state,
        shuffle=True,
    )

    return set(val_ids)


# ============================================================
# Cross-validation indices
# ============================================================

def iter_cv_splits(
    df,
    master_splits,
    id_column="specimen_id",
    validation_fraction=VALIDATION_FRACTION,
    random_state=SEED,
):

    validate_splits(master_splits, id_column)

    ids = df[id_column].astype(str).to_numpy()

    master = master_splits.copy()

    master[id_column] = master[id_column].astype(str)

    development = master.loc[
        master["split"] == "development"
    ]

    folds = sorted(development["fold"].unique())

    for fold in folds:

        outer_train_ids = set(
            development.loc[
                development["fold"] != fold,
                id_column,
            ]
        )

        outer_val_ids = set(
            development.loc[
                development["fold"] == fold,
                id_column,
            ]
        )

        inner_val_ids = get_inner_validation_ids(
            outer_train_ids,
            validation_fraction=validation_fraction,
            random_state=random_state + int(fold),
        )

        inner_train_ids = (
            outer_train_ids - inner_val_ids
        )

        yield {
            "fold": int(fold),

            "train_idx": np.flatnonzero(
                np.isin(ids, list(outer_train_ids))
            ),

            "val_idx": np.flatnonzero(
                np.isin(ids, list(outer_val_ids))
            ),

            "inner_train_idx": np.flatnonzero(
                np.isin(ids, list(inner_train_ids))
            ),

            "inner_val_idx": np.flatnonzero(
                np.isin(ids, list(inner_val_ids))
            ),
        }


# ============================================================
# Final train/test indices
# ============================================================

def get_final_split(
    df,
    master_splits,
    id_column="specimen_id",
    validation_fraction=VALIDATION_FRACTION,
    random_state=SEED,
):

    validate_splits(master_splits, id_column)

    ids = df[id_column].astype(str).to_numpy()

    train_ids = set(
        master_splits.loc[
            master_splits["split"] == "development",
            id_column,
        ].astype(str)
    )

    test_ids = set(
        master_splits.loc[
            master_splits["split"] == "test",
            id_column,
        ].astype(str)
    )

    inner_val_ids = get_inner_validation_ids(
        train_ids,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )

    inner_train_ids = train_ids - inner_val_ids

    return {
        "train_idx": np.flatnonzero(
            np.isin(ids, list(train_ids))
        ),

        "test_idx": np.flatnonzero(
            np.isin(ids, list(test_ids))
        ),

        "inner_train_idx": np.flatnonzero(
            np.isin(ids, list(inner_train_ids))
        ),

        "inner_val_idx": np.flatnonzero(
            np.isin(ids, list(inner_val_ids))
        ),
    }
