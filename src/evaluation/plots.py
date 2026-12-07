"""
Common visualization utilities for morphological regression.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .metrics import (
    compute_metrics,
    compute_errors,
)


# ============================================================
# Default configuration
# ============================================================

DEFAULT_PARAMS = {
    "figsize": (8, 6),
    "dpi": 150,
    "color": "#2878B5",
    "alpha": 0.65,
    "fontsize": 11,
}


# ============================================================
# Figure utilities
# ============================================================

def save_figure(fig, path, dpi=300):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )


def finalize_figure(fig, save_path=None, show=True):

    fig.tight_layout()

    if save_path is not None:
        save_figure(fig, save_path)

    if show:
        plt.show()

    return fig


# ============================================================
# Predicted vs true values
# ============================================================

def plot_predictions(
    y_true,
    y_pred,
    title="Predicted vs reference lengths",
    target="WL",
    figsize=(7, 7),
    color="#2878B5",
    alpha=0.5,
    save_path=None,
    show=True,
):

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    metrics = compute_metrics(y_true, y_pred)

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        y_true,
        y_pred,
        alpha=alpha,
        color=color,
        s=20,
    )

    lower = min(y_true.min(), y_pred.min())
    upper = max(y_true.max(), y_pred.max())

    padding = max((upper - lower) * 0.05, 1e-8)

    lower -= padding
    upper += padding

    ax.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="black",
        linewidth=1.5,
        label="Perfect prediction",
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(f"Reference {target} (mm)")
    ax.set_ylabel(f"Predicted {target} (mm)")
    ax.set_title(title)

    text = (
        f"MAE = {metrics['MAE']:.4f} mm\n"
        f"RMSE = {metrics['RMSE']:.4f} mm\n"
        f"R² = {metrics['R2']:.3f}\n"
        f"N = {metrics['N']}"
    )

    ax.text(
        0.04,
        0.96,
        text,
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "lightgray",
        },
    )

    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Residual plot
# ============================================================

def plot_residuals(
    y_true,
    y_pred,
    target="WL",
    title="Residual analysis",
    figsize=(8, 5),
    color="#2878B5",
    save_path=None,
    show=True,
):

    errors = compute_errors(y_true, y_pred)

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        errors["y_true"],
        errors["error"],
        color=color,
        alpha=0.5,
        s=20,
    )

    ax.axhline(
        0,
        linestyle="--",
        color="black",
    )

    ax.axhline(
        errors["error"].mean(),
        color="red",
        linestyle=":",
        label="Mean residual",
    )

    ax.set_xlabel(f"Reference {target} (mm)")
    ax.set_ylabel("Prediction error (mm)")
    ax.set_title(title)

    ax.grid(alpha=0.2)
    ax.legend()

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Error distribution
# ============================================================

def plot_error_distribution(
    y_true,
    y_pred,
    absolute=False,
    bins=40,
    figsize=(8, 5),
    color="#2878B5",
    save_path=None,
    show=True,
):

    errors = compute_errors(y_true, y_pred)

    column = (
        "abs_error"
        if absolute
        else "error"
    )

    values = errors[column]

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        values,
        bins=bins,
        color=color,
        alpha=0.8,
        edgecolor="white",
    )

    ax.axvline(
        values.mean(),
        linestyle="--",
        color="red",
        label=f"Mean = {values.mean():.4f} mm",
    )

    ax.axvline(
        values.median(),
        linestyle=":",
        color="black",
        label=f"Median = {values.median():.4f} mm",
    )

    ax.set_xlabel(
        "Absolute error (mm)"
        if absolute
        else "Prediction error (mm)"
    )

    ax.set_ylabel("Number of specimens")
    ax.set_title("Error distribution")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Model comparison
# ============================================================

def plot_model_comparison(
    results,
    metric="MAE",
    model_column="model",
    feature_column=None,
    std_column=None,
    title="Model comparison",
    lower_is_better=True,
    figsize=(10, 7),
    color="#2878B5",
    save_path=None,
    show=True,
):

    df = results.copy()

    df = df.sort_values(
        metric,
        ascending=lower_is_better,
    )

    names = df[model_column].astype(str)

    if feature_column is not None:

        names = (
            names
            + " — "
            + df[feature_column].astype(str)
        )

    values = df[metric].to_numpy()

    errors = (
        df[std_column].to_numpy()
        if std_column is not None
        else None
    )

    fig, ax = plt.subplots(figsize=figsize)

    positions = np.arange(len(df))

    ax.barh(
        positions,
        values,
        xerr=errors,
        color=color,
        alpha=0.85,
        capsize=3,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(names)

    ax.invert_yaxis()

    ax.set_xlabel(metric)
    ax.set_title(title)

    ax.grid(axis="x", alpha=0.2)
    ax.margins(x=0.15)

    for position, value in zip(positions, values):

        ax.annotate(
            f"{value:.4f}",
            xy=(value, position),
            xytext=(5 if value >= 0 else -5, 0),
            textcoords="offset points",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=9,
        )

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Compare feature sets
# ============================================================

def plot_feature_comparison(
    results,
    metric="MAE_mean",
    model_column="model",
    feature_column="feature_set",
    figsize=(12, 6),
    save_path=None,
    show=True,
):

    pivot = results.pivot(
        index=model_column,
        columns=feature_column,
        values=metric,
    )

    fig, ax = plt.subplots(figsize=figsize)

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Model")
    ax.set_title("Feature set comparison")

    ax.tick_params(axis="x", rotation=45)

    ax.legend(title="Feature set")

    ax.grid(axis="y", alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Cross-validation results
# ============================================================

def plot_cv_scores(
    scores,
    metric="MAE",
    figsize=(10, 6),
    save_path=None,
    show=True,
):

    groups = list(scores.groupby("model"))

    values = [
        group[metric].dropna().to_numpy()
        for _, group in groups
    ]

    names = [
        name for name, _ in groups
    ]

    fig, ax = plt.subplots(figsize=figsize)

    ax.boxplot(
        values,
        showmeans=True,
        patch_artist=True,
        boxprops={
            "facecolor": "#2878B5",
            "alpha": 0.4,
        },
    )

    ax.set_xticks(
        np.arange(1, len(names) + 1)
    )

    ax.set_xticklabels(
        names,
        rotation=45,
        ha="right",
    )

    ax.set_ylabel(metric)
    ax.set_title("Cross-validation performance")

    ax.grid(axis="y", alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Neural network learning curves
# ============================================================

def plot_training_history(
    history,
    metric="mae",
    best_epoch=None,
    figsize=(9, 5),
    save_path=None,
    show=True,
):

    df = pd.DataFrame(history)

    if df.empty:
        raise ValueError("Empty training history.")

    fig, ax = plt.subplots(figsize=figsize)

    train_column = f"train_{metric}"
    val_column = f"val_{metric}"

    plotted = False

    if train_column in df.columns:

        ax.plot(
            df["epoch"],
            df[train_column],
            label="Training",
        )

        plotted = True

    if val_column in df.columns:

        ax.plot(
            df["epoch"],
            df[val_column],
            label="Validation",
        )

        plotted = True

    if not plotted:
        raise ValueError(
            f"Metric not found: {metric}"
        )

    if best_epoch is not None:

        ax.axvline(
            best_epoch,
            linestyle="--",
            color="green",
            label=f"Best epoch: {best_epoch}",
        )

    # Mark changes between ResNet training phases.
    if "phase" in df.columns:

        changes = df["phase"].ne(
            df["phase"].shift()
        )

        for _, row in df.loc[changes].iloc[1:].iterrows():

            ax.axvline(
                row["epoch"],
                color="gray",
                linestyle=":",
            )

            ax.text(
                row["epoch"],
                0.95,
                row["phase"],
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                fontsize=9,
            )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.upper())
    ax.set_title("Training history")

    ax.legend()
    ax.grid(alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Feature importance
# ============================================================

def plot_feature_importance(
    importance,
    top_n=20,
    figsize=(9, 7),
    color="#2878B5",
    save_path=None,
    show=True,
):

    df = importance.nlargest(
        top_n,
        "importance_mean",
    ).sort_values(
        "importance_mean"
    )

    fig, ax = plt.subplots(figsize=figsize)

    ax.barh(
        df["feature"],
        df["importance_mean"],
        xerr=(
            df["importance_std"]
            if "importance_std" in df.columns
            else None
        ),
        color=color,
        alpha=0.8,
        capsize=3,
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )

    ax.set_xlabel("Increase in MAE (mm)")
    ax.set_title("Permutation feature importance")

    ax.grid(axis="x", alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Relative error distribution
# ============================================================

def plot_relative_errors(
    y_true,
    y_pred,
    max_error=None,
    bins=40,
    figsize=(8, 5),
    save_path=None,
    show=True,
):

    errors = compute_errors(
        y_true,
        y_pred,
    )["relative_error"].dropna()

    if errors.empty:
        raise ValueError("No valid relative errors.")

    median = errors.median()

    displayed = errors

    if max_error is not None:

        displayed = errors[
            errors <= max_error
        ]

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        displayed,
        bins=bins,
        color="#2878B5",
        alpha=0.8,
        edgecolor="white",
    )

    ax.axvline(
        median,
        linestyle="--",
        color="red",
        label=f"Median = {median:.2f}%",
    )

    ax.set_xlabel("Absolute relative error (%)")
    ax.set_ylabel("Number of specimens")

    ax.set_title(
        f"Relative errors — {len(displayed)}/{len(errors)} shown"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )


# ============================================================
# Bland-Altman plot
# ============================================================

def plot_bland_altman(
    y_true,
    y_pred,
    figsize=(8, 5),
    save_path=None,
    show=True,
):

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred) or len(y_true) < 2:
        raise ValueError("Invalid prediction dimensions.")

    means = (y_true + y_pred) / 2
    differences = y_pred - y_true

    bias = differences.mean()
    std = differences.std(ddof=1)

    upper = bias + 1.96 * std
    lower = bias - 1.96 * std

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        means,
        differences,
        alpha=0.5,
        s=20,
    )

    ax.axhline(
        bias,
        color="black",
        label=f"Bias = {bias:.4f} mm",
    )

    ax.axhline(
        upper,
        color="red",
        linestyle="--",
        label=f"Upper limit = {upper:.4f} mm",
    )

    ax.axhline(
        lower,
        color="red",
        linestyle="--",
        label=f"Lower limit = {lower:.4f} mm",
    )

    ax.set_xlabel("Mean length (mm)")
    ax.set_ylabel("Prediction − reference (mm)")
    ax.set_title("Bland-Altman analysis")

    ax.legend()
    ax.grid(alpha=0.2)

    return finalize_figure(
        fig, save_path, show
    )
