"""
Huber Regression model.
"""

from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "epsilon": 1.35,
    "alpha": 0.0001,
    "fit_intercept": True,
    "max_iter": 1000,
    "tol": 1e-5,
    "warm_start": False,
    "standardize": True,
}


PARAM_GRID = {
    "epsilon": [1.1, 1.35, 1.8],
}


def Huber(
    epsilon=1.35,
    alpha=0.0001,
    fit_intercept=True,
    max_iter=1000,
    tol=1e-5,
    warm_start=False,
    standardize=True,
):
    model = HuberRegressor(
        epsilon=epsilon,
        alpha=alpha,
        fit_intercept=fit_intercept,
        max_iter=max_iter,
        tol=tol,
        warm_start=warm_start,
    )

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
