"""
Gradient Boosting Regression model.
"""

from sklearn.ensemble import GradientBoostingRegressor


DEFAULT_PARAMS = {
    "loss": "absolute_error",
    "n_estimators": 150,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "subsample": 1.0,
    "max_features": None,
    "random_state": 42,
}


PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [1, 2, 3],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_samples_leaf": [3, 8, 16],
}


def GradientBoosting(
    loss="absolute_error",
    n_estimators=150,
    max_depth=2,
    learning_rate=0.05,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=1.0,
    max_features=None,
    random_state=42,
):
    return GradientBoostingRegressor(
        loss=loss,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        max_features=max_features,
        random_state=random_state,
    )
