"""
Evaluation metrics and error analysis
for morphological regression.
"""

import numpy as np
import pandas as pd

from ..training.benchmark import compute_metrics


# ============================================================
# Detailed prediction errors
# ============================================================

def compute_errors(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("Prediction dimensions do not match.")

    errors = y_pred - y_true

    relative_errors = np.divide(
        np.abs(errors),
        np.abs(y_true),
        out=np.full(len(y_true), np.nan),
        where=y_true != 0,
    )

    return pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "error": errors,
        "abs_error": np.abs(errors),
        "squared_error": errors ** 2,
        "relative_error": relative_errors * 100,
    })


# ============================================================
# Evaluate prediction DataFrame
# ============================================================

def evaluate_predictions(predictions):

    return compute_metrics(
        predictions["y_true"],
        predictions["y_pred"],
    )


# ============================================================
# Compare models
# ============================================================

def compare_models(
    predictions,
    groupby=("model",),
    sort_by="MAE",
):

    groupby = list(groupby)

    results = []

    for keys, group in predictions.groupby(groupby):

        if not isinstance(keys, tuple):
            keys = (keys,)

        result = dict(zip(groupby, keys))

        result.update(
            evaluate_predictions(group)
        )

        results.append(result)

    return pd.DataFrame(results).sort_values(
        sort_by
    ).reset_index(drop=True)


# ============================================================
# Worst predictions
# ============================================================

def get_worst_predictions(
    predictions,
    n=20,
    metric="abs_error",
):

    df = predictions.copy()

    errors = compute_errors(
        df["y_true"],
        df["y_pred"],
    )

    for column in errors.columns:

        if column not in ("y_true", "y_pred"):
            df[column] = errors[column].to_numpy()

    if metric not in df.columns:
        raise ValueError(f"Unknown metric: {metric}")

    return df.sort_values(
        metric,
        ascending=False,
    ).head(n)


# ============================================================
# Errors by specimen size
# ============================================================

def evaluate_by_size(
    predictions,
    n_bins=4,
):

    df = predictions.copy()

    df["size_group"] = pd.qcut(
        df["y_true"],
        q=n_bins,
        duplicates="drop",
    )

    results = []

    for size_group, group in df.groupby(
        "size_group",
        observed=True,
    ):

        result = {
            "size_group": str(size_group),
            "min_length": group["y_true"].min(),
            "max_length": group["y_true"].max(),
        }

        result.update(
            evaluate_predictions(group)
        )

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# Errors by mask quality or any categorical variable
# ============================================================

def evaluate_by_group(
    predictions,
    column,
):

    results = []

    for value, group in predictions.groupby(
        column,
        observed=True,
        dropna=False,
    ):

        result = {column: value}

        result.update(
            evaluate_predictions(group)
        )

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# Coverage
# ============================================================

def compute_coverage(
    total_ids,
    predicted_ids,
):

    total = set(map(str, total_ids))
    predicted = set(map(str, predicted_ids))

    if not total:
        raise ValueError("Empty reference dataset.")

    valid = total & predicted

    return {
        "N_total": len(total),
        "N_predicted": len(valid),
        "N_missing": len(total - valid),
        "coverage": len(valid) / len(total),
        "coverage_percent": 100 * len(valid) / len(total),
    }


# ============================================================
# Improvement over baseline
# ============================================================

def compute_improvement(
    model_mae,
    baseline_mae,
):

    if baseline_mae <= 0:
        raise ValueError("Baseline MAE must be positive.")

    return (
        100
        * (baseline_mae - model_mae)
        / baseline_mae
    )


# ============================================================
# Paired model comparison
# ============================================================

def compare_paired_models(
    predictions_a,
    predictions_b,
    id_column="specimen_id",
):

    a = predictions_a[
        [id_column, "y_true", "y_pred"]
    ].copy()

    b = predictions_b[
        [id_column, "y_true", "y_pred"]
    ].copy()

    a[id_column] = a[id_column].astype(str)
    b[id_column] = b[id_column].astype(str)

    merged = a.merge(
        b,
        on=id_column,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    if merged.empty:
        raise ValueError("No common specimens.")

    if not np.allclose(
        merged["y_true_a"],
        merged["y_true_b"],
    ):
        raise ValueError("Reference targets do not match.")

    error_a = np.abs(
        merged["y_pred_a"] - merged["y_true_a"]
    )

    error_b = np.abs(
        merged["y_pred_b"] - merged["y_true_b"]
    )

    return {
        "N_common": len(merged),
        "MAE_a": float(error_a.mean()),
        "MAE_b": float(error_b.mean()),
        "MAE_difference": float(
            error_a.mean() - error_b.mean()
        ),
        "A_better_percent": float(
            100 * (error_a < error_b).mean()
        ),
        "B_better_percent": float(
            100 * (error_b < error_a).mean()
        ),
        "Tie_percent": float(
            100 * (error_a == error_b).mean()
        ),
    }


# ============================================================
# Permutation feature importance
# ============================================================

def permutation_importance(
    model,
    X,
    y,
    feature_names=None,
    n_repeats=10,
    random_state=42,
):

    rng = np.random.default_rng(random_state)

    y = np.asarray(y).reshape(-1)

    # Support both tabular and multimodal models.
    if isinstance(X, tuple):

        visual, numerical = X

        numerical = np.asarray(numerical)

        def make_inputs(features):
            return visual, features

    else:

        numerical = np.asarray(X)

        def make_inputs(features):
            return features

    if numerical.ndim != 2 or len(numerical) != len(y):
        raise ValueError("Invalid feature dimensions.")

    if n_repeats < 1:
        raise ValueError("n_repeats must be positive.")

    n_features = numerical.shape[1]

    if feature_names is None:

        feature_names = [
            f"feature_{i}"
            for i in range(n_features)
        ]

    if len(feature_names) != n_features:
        raise ValueError("Invalid feature names.")

    baseline_predictions = model.predict(
        make_inputs(numerical)
    )

    baseline_mae = compute_metrics(
        y,
        baseline_predictions,
    )["MAE"]

    results = []

    for column in range(n_features):

        importances = []

        for _ in range(n_repeats):

            permuted = numerical.copy()

            permuted[:, column] = rng.permutation(
                numerical[:, column]
            )

            predictions = model.predict(
                make_inputs(permuted)
            )

            mae = compute_metrics(
                y,
                predictions,
            )["MAE"]

            importances.append(
                mae - baseline_mae
            )

        results.append({
            "feature": feature_names[column],
            "importance_mean": np.mean(importances),
            "importance_std": np.std(importances),
            "baseline_mae": baseline_mae,
        })

    return pd.DataFrame(results).sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)
