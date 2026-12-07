"""
Ridge Regression model.
"""

from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import StandardScaler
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
}


PARAM_GRID = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
}


def Ridge(
    alpha=1.0,
    fit_intercept=True,
    solver="auto",
    max_iter=None,
    tol=1e-4,
    positive=False,
    standardize=True,
    random_state=42,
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

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
