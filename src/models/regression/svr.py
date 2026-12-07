"""
Support Vector Regression model.
"""

from sklearn.svm import SVR as SklearnSVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "C": 10.0,
    "kernel": "rbf",
    "gamma": "scale",
    "epsilon": 0.05,
    "degree": 3,
    "coef0": 0.0,
    "tol": 1e-3,
    "shrinking": True,
    "cache_size": 200,
    "max_iter": -1,
    "standardize": True,
}


PARAM_GRID = {
    "C": [1.0, 10.0, 100.0],
    "gamma": ["scale", 0.01, 0.1],
    "epsilon": [0.01, 0.05, 0.1],
}


def SVR(
    C=10.0,
    kernel="rbf",
    gamma="scale",
    epsilon=0.05,
    degree=3,
    coef0=0.0,
    tol=1e-3,
    shrinking=True,
    cache_size=200,
    max_iter=-1,
    standardize=True,
):
    model = SklearnSVR(
        C=C,
        kernel=kernel,
        gamma=gamma,
        epsilon=epsilon,
        degree=degree,
        coef0=coef0,
        tol=tol,
        shrinking=shrinking,
        cache_size=cache_size,
        max_iter=max_iter,
    )

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
