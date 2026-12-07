"""
Histogram Gradient Boosting Regression model.
"""

from sklearn.ensemble import HistGradientBoostingRegressor


DEFAULT_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 150,
    "max_leaf_nodes": 15,
    "l2_regularization": 1.0,
    "learning_rate": 0.1,
    "min_samples_leaf": 20,
    "max_depth": None,
    "max_bins": 255,
    "early_stopping": False,
    "validation_fraction": 0.1,
    "n_iter_no_change": 10,
    "tol": 1e-7,
    "random_state": 42,
}


PARAM_GRID = {
    "max_iter": [100, 200, 300],
    "max_leaf_nodes": [7, 15, 31],
    "l2_regularization": [0.0, 1.0, 10.0],
    "min_samples_leaf": [10, 20, 40],
}


def HistGradientBoosting(
    loss="absolute_error",
    max_iter=150,
    max_leaf_nodes=15,
    l2_regularization=1.0,
    learning_rate=0.1,
    min_samples_leaf=20,
    max_depth=None,
    max_bins=255,
    early_stopping=False,
    validation_fraction=0.1,
    n_iter_no_change=10,
    tol=1e-7,
    random_state=42,
):
    return HistGradientBoostingRegressor(
        loss=loss,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2_regularization,
        learning_rate=learning_rate,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        max_bins=max_bins,
        early_stopping=early_stopping,
        validation_fraction=validation_fraction,
        n_iter_no_change=n_iter_no_change,
        tol=tol,
        random_state=random_state,
    )
