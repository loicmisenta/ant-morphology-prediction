"""
K-Nearest Neighbors Regression model.
"""

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "n_neighbors": 5,
    "weights": "uniform",
    "algorithm": "auto",
    "leaf_size": 30,
    "p": 2,
    "metric": "minkowski",
    "n_jobs": -1,
    "standardize": True,
}


PARAM_GRID = {
    "n_neighbors": [3, 5, 10, 20],
    "weights": ["uniform", "distance"],
}


def KNN(
    n_neighbors=5,
    weights="uniform",
    algorithm="auto",
    leaf_size=30,
    p=2,
    metric="minkowski",
    n_jobs=-1,
    standardize=True,
):
    model = KNeighborsRegressor(
        n_neighbors=n_neighbors,
        weights=weights,
        algorithm=algorithm,
        leaf_size=leaf_size,
        p=p,
        metric=metric,
        n_jobs=n_jobs,
    )

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
