"""
ElasticNet Regression model.
"""

from sklearn.linear_model import ElasticNet as SklearnElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "alpha": 0.001,
    "l1_ratio": 0.5,
    "fit_intercept": True,
    "max_iter": 10000,
    "tol": 1e-4,
    "positive": False,
    "selection": "cyclic",
    "standardize": True,
    "random_state": 42,
}


PARAM_GRID = {
    "alpha": [0.0001, 0.001, 0.01, 0.1],
    "l1_ratio": [0.1, 0.5, 0.9],
}


def ElasticNet(
    alpha=0.001,
    l1_ratio=0.5,
    fit_intercept=True,
    max_iter=10000,
    tol=1e-4,
    positive=False,
    selection="cyclic",
    standardize=True,
    random_state=42,
):
    model = SklearnElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        fit_intercept=fit_intercept,
        max_iter=max_iter,
        tol=tol,
        positive=positive,
        selection=selection,
        random_state=random_state,
    )

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
