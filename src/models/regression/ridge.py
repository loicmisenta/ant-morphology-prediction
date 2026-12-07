"""
Ridge Regression with optional log-log transformation.
"""

import numpy as np

from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "alpha": 1.0,
    "fit_intercept": True,
    "solver": "auto",
    "max_iter": None,
    "tol": 1e-4,
    "positive": False,
    "standardize": True,
    "random_state": 42,
    "log_log": False,
}


PARAM_GRID = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
}


def safe_log(X):

    return np.log(
        np.clip(
            np.asarray(X, dtype=float),
            1e-6,
            None,
        )
    )


def Ridge(
    alpha=1.0,
    fit_intercept=True,
    solver="auto",
    max_iter=None,
    tol=1e-4,
    positive=False,
    standardize=True,
    random_state=42,
    log_log=False,
):

    model = SklearnRidge(
        alpha=alpha,
        fit_intercept=fit_intercept,
        solver=solver,
        max_iter=max_iter,
        tol=tol,
        positive=positive,
        random_state=random_state,
    )

    steps = []

    if log_log:
        steps.append(
            FunctionTransformer(safe_log)
        )

    if standardize:
        steps.append(StandardScaler())

    steps.append(model)

    regressor = make_pipeline(*steps)

    if log_log:

        return TransformedTargetRegressor(
            regressor=regressor,
            func=np.log,
            inverse_func=np.exp,
        )

    return regressor
