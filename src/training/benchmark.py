"""
Common benchmark for tabular and visual regression models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from time import perf_counter
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import (
    ParameterGrid,
    ParameterSampler,
)

from .registry import (
    create_model,
    get_default_params,
    get_param_grid,
    requires_inner_validation,
)

from .splits import (
    attach_splits,
    iter_cv_splits,
    get_final_split,
)


SEED = 42


# ============================================================
# Input indexing
# ============================================================

def subset_inputs(X, indices):

    # CNN and ResNet inputs: (visual, numerical)
    if isinstance(X, tuple):

        return tuple(
            subset_inputs(array, indices)
            for array in X
        )

    # Pandas DataFrames
    if hasattr(X, "iloc"):
        return X.iloc[indices]

    return X[indices]


def input_length(X):

    if isinstance(X, tuple):

        lengths = [
            input_length(array)
            for array in X
        ]

        if not lengths or len(set(lengths)) != 1:
            raise ValueError("Inconsistent input lengths.")

        return lengths[0]

    return len(X)


def validate_inputs(X, y, df):

    if not (
        input_length(X) == len(y) == len(df)
    ):
        raise ValueError("Input dimensions do not match.")

    if not np.isfinite(y).all():
        raise ValueError("Invalid target values.")


# ============================================================
# Common evaluation metrics
# ============================================================

def compute_metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float,
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    ).reshape(-1)

    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("Invalid prediction dimensions.")

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError("Non-finite values.")

    errors = y_pred - y_true

    nonzero = y_true != 0

    relative_errors = (
        np.abs(errors[nonzero])
        / np.abs(y_true[nonzero])
    )

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        ) if len(y_true) > 1 else np.nan,

        "MedianAE": float(
            np.median(np.abs(errors))
        ),

        "MedianRE": float(
            100 * np.median(relative_errors)
        ) if nonzero.any() else np.nan,

        "Bias": float(
            np.mean(errors)
        ),

        "N": len(y_true),
    }


# ============================================================
# Shared training data cleaning
# ============================================================

UNCERTAIN_SCALE_PATTERN = r"assum|please check|\bweak\b"


def clean_training_rows(
    train_df,
    max_ratio=3.0,
    scale_threshold=0.10,
    target_column="WL",
    length_column="thorax_projected_length_mm",
):

    required = [
        "scale_comments",
        "scale_relative_error",
        target_column,
        length_column,
    ]

    missing = [
        col for col in required
        if col not in train_df.columns
    ]

    if missing:
        raise ValueError(f"Missing cleaning columns: {missing}")

    uncertain = (
        train_df["scale_comments"]
        .astype("string")
        .str.contains(
            UNCERTAIN_SCALE_PATTERN,
            case=False,
            na=False,
        )
        .to_numpy(dtype=bool)
    )

    disagree = (
        pd.to_numeric(
            train_df["scale_relative_error"],
            errors="coerce",
        )
        .gt(scale_threshold)
        .to_numpy(dtype=bool)
    )

    lengths = train_df[length_column].to_numpy(dtype=float)
    targets = train_df[target_column].to_numpy(dtype=float)

    if not (
        np.isfinite(lengths).all()
        and np.isfinite(targets).all()
        and (lengths > 0).all()
        and (targets > 0).all()
    ):
        raise ValueError("Log-log cleaning requires positive values.")

    x = np.log(lengths)
    y = np.log(targets)

    # Fit the log-log trend on the training fold only.
    reference = ~uncertain

    if reference.sum() < 2 or np.ptp(x[reference]) == 0:
        raise ValueError("Insufficient data for log-log cleaning.")

    a, b = np.polyfit(
        x[reference],
        y[reference],
        1,
    )

    outlier = (
        np.abs(y - (a * x + b))
        > np.log(max_ratio)
    )

    return ~(uncertain | disagree | outlier)


# ============================================================
# Apply training protocol to a split
# ============================================================

def apply_training_protocol(
    df,
    split,
    cleaning=None,
    target="WL",
    id_column="specimen_id",
    validation_fraction=0.15,
    random_state=42,
):

    # Preserve the previous benchmark behavior when unspecified.
    if cleaning is None:
        return split

    if cleaning not in ("raw", "clean"):
        raise ValueError(f"Unknown cleaning mode: {cleaning}")

    if cleaning == "clean" and target.upper() != "WL":
        raise ValueError(
            "The current cleaning protocol is defined for WL only."
        )

    result = dict(split)

    train_idx = np.asarray(
        split["train_idx"],
        dtype=int,
    )

    # Match historical specimen ordering.
    ids = df.iloc[train_idx][id_column].astype(str).to_numpy()

    train_idx = train_idx[np.argsort(ids)]

    if cleaning == "clean":

        keep = clean_training_rows(
            df.iloc[train_idx]
        )

        train_idx = train_idx[keep]

    if len(train_idx) < 2:
        raise ValueError("Insufficient training samples.")

    # Match the shared CNN protocol:
    # cleaning first, inner validation split second.
    inner_train_idx, inner_val_idx = train_test_split(
        train_idx,
        test_size=validation_fraction,
        random_state=random_state,
        shuffle=True,
    )

    result["train_idx"] = train_idx
    result["inner_train_idx"] = inner_train_idx
    result["inner_val_idx"] = inner_val_idx

    # Outer validation and test indices remain unchanged.

    return result



# ============================================================
# Fit any model
# ============================================================

def fit_model(
    model_name,
    model,
    X,
    y,
    split,
    same_training_rows=False,
):

    if requires_inner_validation(model_name):

        train_idx = split["inner_train_idx"]
        val_idx = split["inner_val_idx"]

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError("Empty neural training split.")

        model.fit(
            subset_inputs(X, train_idx),
            y[train_idx],
            X_val=subset_inputs(X, val_idx),
            y_val=y[val_idx],
        )

    else:

        train_idx = (
            split["inner_train_idx"]
            if same_training_rows
            else split["train_idx"]
        )

        if len(train_idx) == 0:
            raise ValueError("Empty training split.")

        model.fit(
            subset_inputs(X, train_idx),
            y[train_idx],
        )

    return model


# ============================================================
# Cross-validation
# ============================================================

def cross_validate(
    model_name,
    X,
    y,
    df,
    master_splits,
    params=None,
    id_column="specimen_id",
    validation_fraction=0.15,
    random_state=SEED,
    same_training_rows=False,
    verbose=True,
    cleaning=None,
    target="WL",
    wandb_run=None,
    history_dir=None,
):
    
    params = dict(params or {})

    y = np.asarray(
        y,
        dtype=np.float32,
    ).reshape(-1)

    validate_inputs(X, y, df)

    df = attach_splits(
        df,
        master_splits,
        id_column=id_column,
    )

    fold_results = []
    predictions = []

    for split in iter_cv_splits(
        df,
        master_splits,
        id_column=id_column,
        validation_fraction=validation_fraction,
        random_state=random_state,
    ):

        fold = split["fold"]

        split = apply_training_protocol(
            df,
            split,
            cleaning=cleaning,
            target=target,
            id_column=id_column,
            validation_fraction=validation_fraction,
            random_state=random_state,
        )

        val_idx = split["val_idx"]

        if len(val_idx) == 0:
            raise ValueError(
                f"Empty validation fold: {fold}"
            )

        start_time = perf_counter()

        # New independent model for every fold
        model = create_model(
            model_name,
            **params,
        )

        model = fit_model(
            model_name,
            model,
            X,
            y,
            split,
            same_training_rows=same_training_rows,
        )

        y_pred = model.predict(
            subset_inputs(X, val_idx)
        )

        y_pred = np.asarray(y_pred).reshape(-1)

        metrics = compute_metrics(
            y[val_idx],
            y_pred,
        )

        metrics.update({
            "model": model_name,
            "fold": fold,
        })

        # Keep training diagnostics separate from the untouched test set.
        metrics["duration_seconds"] = perf_counter() - start_time
        if history_dir is not None or wandb_run is not None:
            fit_idx = (
                split["inner_train_idx"]
                if requires_inner_validation(model_name) or same_training_rows
                else split["train_idx"]
            )
            # Bounded query batches for in-sample diagnostics (especially TabPFN).
            train_pred = np.concatenate([
                np.asarray(model.predict(subset_inputs(X, fit_idx[i:i + 512]))).reshape(-1)
                for i in range(0, len(fit_idx), 512)
            ])
            train_metrics = compute_metrics(y[fit_idx], train_pred)
            metrics.update({
                "Train_MAE": train_metrics["MAE"],
                "Train_RMSE": train_metrics["RMSE"],
                "N_train": len(fit_idx),
            })
            history = getattr(model, "history_", None)
            if history:
                history_df = pd.DataFrame(history)
                history_df.insert(0, "fold", int(fold))
                metrics["best_epoch"] = int(model.best_epoch_)
                metrics["epochs_ran"] = len(history_df)
                if history_dir is not None:
                    history_path = Path(history_dir) / "history"
                    history_path.mkdir(parents=True, exist_ok=True)
                    history_df.to_csv(history_path / f"fold_{int(fold) + 1}.csv", index=False)
                if wandb_run is not None:
                    prefix = f"learning/fold_{int(fold) + 1}"
                    step = f"{prefix}/epoch"
                    wandb_run.define_metric(step)
                    numeric = [key for key in history_df.select_dtypes(include="number").columns
                               if key not in ("fold", "epoch")]
                    for key in numeric:
                        wandb_run.define_metric(f"{prefix}/{key}", step_metric=step)
                    for row in history_df.to_dict("records"):
                        payload = {step: int(row["epoch"])}
                        payload.update({f"{prefix}/{key}": float(row[key]) for key in numeric})
                        wandb_run.log(payload)
                    wandb_run.summary[f"{prefix}/best_epoch"] = metrics["best_epoch"]
                    wandb_run.summary[f"{prefix}/epochs_ran"] = metrics["epochs_ran"]

        fold_results.append(metrics)

        if wandb_run is not None:

            uses_inner_split = (
                requires_inner_validation(model_name)
                or same_training_rows
            )

            fit_idx = (
                split["inner_train_idx"]
                if uses_inner_split
                else split["train_idx"]
            )

            wandb_run.log({
                "fold": int(fold) + 1,
                "cv/MAE": metrics["MAE"],
                "cv/RMSE": metrics["RMSE"],
                "cv/R2": metrics["R2"],
                "cv/MedianAE": metrics["MedianAE"],
                "cv/MedianRE": metrics["MedianRE"],
                "cv/Bias": metrics["Bias"],
                "cv/n_train": len(fit_idx),
                "cv/n_validation": len(val_idx),
                "cv/duration_seconds": metrics["duration_seconds"],
                **{f"cv/{key}": metrics[key] for key in
                   ("Train_MAE", "Train_RMSE", "best_epoch", "epochs_ran") if key in metrics},
            })

        predictions.append(
            pd.DataFrame({
                id_column: df.iloc[val_idx][
                    id_column
                ].to_numpy(),

                "model": model_name,
                "fold": fold,
                "y_true": y[val_idx],
                "y_pred": y_pred,
                "error": y_pred - y[val_idx],
                "abs_error": np.abs(
                    y_pred - y[val_idx]
                ),
            })
        )

        if verbose:

            print(
                f"{model_name} | "
                f"Fold {fold + 1} | "
                f"MAE = {metrics['MAE']:.4f} mm"
            )

        del model

    df_scores = pd.DataFrame(fold_results)

    df_predictions = pd.concat(
        predictions,
        ignore_index=True,
    )

    if wandb_run is not None:

        summary = summarize_cv(df_scores)

        for key, value in summary.items():

            wandb_run.summary[f"cv/{key}"] = value

    return df_scores, df_predictions


# ============================================================
# Summarize cross-validation
# ============================================================

def summarize_cv(df_scores):

    metrics = [
        "MAE",
        "RMSE",
        "R2",
        "MedianAE",
        "MedianRE",
        "Bias",
    ]

    metrics += [key for key in ("Train_MAE", "Train_RMSE", "best_epoch", "epochs_ran", "duration_seconds")
                if key in df_scores.columns]
    summary = {}

    for metric in metrics:

        summary[f"{metric}_mean"] = float(
            df_scores[metric].mean()
        )

        summary[f"{metric}_std"] = float(
            df_scores[metric].std(ddof=1)
        )

    summary["N"] = int(df_scores["N"].sum())

    summary["n_folds"] = len(df_scores)

    return summary


# ============================================================
# Generate hyperparameter configurations
# ============================================================

def generate_configurations(
    model_name,
    search="random",
    n_iter=20,
    random_state=SEED,
    include_default=True,
):

    defaults = get_default_params(model_name)
    grid = get_param_grid(model_name)

    configurations = []

    if include_default:
        configurations.append(defaults.copy())

    if not grid:

        return configurations or [defaults.copy()]

    if search == "grid":

        candidates = ParameterGrid(grid)

    elif search == "random":

        if n_iter < 1:
            raise ValueError("n_iter must be positive.")

        total = len(ParameterGrid(grid))

        candidates = ParameterSampler(
            grid,
            n_iter=min(n_iter, total),
            random_state=random_state,
        )

    else:

        raise ValueError(
            f"Unknown search method: {search}"
        )

    for candidate in candidates:

        configuration = defaults.copy()

        configuration.update(candidate)

        if configuration not in configurations:

            configurations.append(configuration)

    return configurations


# ============================================================
# Hyperparameter optimization
# ============================================================

def search_hyperparameters(
    model_name,
    X,
    y,
    df,
    master_splits,
    search="random",
    n_iter=20,
    id_column="specimen_id",
    validation_fraction=0.15,
    random_state=SEED,
    same_training_rows=False,
    verbose=True,
    cleaning=None,
    target="WL",
):

    configurations = generate_configurations(
        model_name,
        search=search,
        n_iter=n_iter,
        random_state=random_state,
    )

    results = []

    best_mae = float("inf")

    best_params = None
    best_predictions = None

    for index, params in enumerate(configurations):

        if verbose:

            print(
                f"\n{model_name} | "
                f"Configuration {index + 1}/"
                f"{len(configurations)}"
            )

            print(params)

        scores, predictions = cross_validate(
            model_name=model_name,
            X=X,
            y=y,
            df=df,
            master_splits=master_splits,
            params=params,
            id_column=id_column,
            validation_fraction=validation_fraction,
            random_state=random_state,
            same_training_rows=same_training_rows,
            verbose=False,
            cleaning=cleaning,
            target=target,
        )

        summary = summarize_cv(scores)

        summary["model"] = model_name
        summary["params"] = params
        summary["configuration"] = index

        results.append(summary)

        if verbose:

            print(
                f"CV MAE = "
                f"{summary['MAE_mean']:.4f} "
                f"± {summary['MAE_std']:.4f} mm"
            )

        if summary["MAE_mean"] < best_mae:

            best_mae = summary["MAE_mean"]

            best_params = params.copy()

            best_predictions = predictions.copy()

    df_results = pd.DataFrame(results)

    df_results = df_results.sort_values(
        "MAE_mean"
    ).reset_index(drop=True)

    return (
        df_results,
        best_params,
        best_predictions,
    )


# ============================================================
# Final test evaluation
# ============================================================

def evaluate_test(
    model_name,
    X,
    y,
    df,
    master_splits,
    params=None,
    id_column="specimen_id",
    validation_fraction=0.15,
    random_state=SEED,
    same_training_rows=False,
    cleaning=None,
    target="WL",
):

    y = np.asarray(
        y,
        dtype=np.float32,
    ).reshape(-1)

    validate_inputs(X, y, df)

    df = attach_splits(
        df,
        master_splits,
        id_column=id_column,
    )

    split = get_final_split(
        df,
        master_splits,
        id_column=id_column,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )
    
    split = apply_training_protocol(
        df,
        split,
        cleaning=cleaning,
        target=target,
        id_column=id_column,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )

    test_idx = split["test_idx"]

    if len(test_idx) == 0:
        raise ValueError("Empty test set.")

    model = create_model(
        model_name,
        **(params or {}),
    )

    model = fit_model(
        model_name,
        model,
        X,
        y,
        split,
        same_training_rows=same_training_rows,
    )

    y_pred = model.predict(
        subset_inputs(X, test_idx)
    )

    y_pred = np.asarray(y_pred).reshape(-1)

    metrics = compute_metrics(
        y[test_idx],
        y_pred,
    )

    metrics["model"] = model_name

    predictions = pd.DataFrame({

        id_column: df.iloc[test_idx][
            id_column
        ].to_numpy(),

        "model": model_name,
        "split": "test",
        "y_true": y[test_idx],
        "y_pred": y_pred,
        "error": y_pred - y[test_idx],
        "abs_error": np.abs(
            y_pred - y[test_idx]
        ),
    })

    return model, metrics, predictions


# ============================================================
# Find common specimens across experiments
# ============================================================

def get_common_ids(
    *dataframes,
    id_column="specimen_id",
):

    if not dataframes:
        raise ValueError("Provide at least one DataFrame.")

    id_sets = [

        set(df[id_column].astype(str))

        for df in dataframes
    ]

    return sorted(
        set.intersection(*id_sets)
    )
