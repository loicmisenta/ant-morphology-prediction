"""
Random Forest Regression model.
"""

from sklearn.ensemble import RandomForestRegressor


DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "min_samples_split": 2,
    "min_samples_leaf": 3,
    "max_features": 1.0,
    "criterion": "squared_error",
    "bootstrap": True,
    "max_samples": None,
    "random_state": 42,
    "n_jobs": 2,
}


PARAM_GRID = {
    "n_estimators": [200, 300, 500],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 3, 5, 8],
    "max_features": [0.7, 1.0],
}


def RandomForest(
    n_estimators=300,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=3,
    max_features=1.0,
    criterion="squared_error",
    bootstrap=True,
    max_samples=None,
    random_state=42,
    n_jobs=2,
):
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        criterion=criterion,
        bootstrap=bootstrap,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=n_jobs,
    )
