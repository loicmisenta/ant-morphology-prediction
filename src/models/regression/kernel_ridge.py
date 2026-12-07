"""
Kernel Ridge Regression model.
"""

from sklearn.kernel_ridge import KernelRidge as SklearnKernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "alpha": 1.0,
    "kernel": "rbf",
    "gamma": 0.01,
    "degree": 3,
    "coef0": 1.0,
    "standardize": True,
}


PARAM_GRID = {
    "alpha": [0.01, 0.1, 1.0, 10.0],
    "gamma": [0.001, 0.01, 0.1],
}


def KernelRidge(
    alpha=1.0,
    kernel="rbf",
    gamma=0.01,
    degree=3,
    coef0=1.0,
    standardize=True,
):
    model = SklearnKernelRidge(
        alpha=alpha,
        kernel=kernel,
        gamma=gamma,
        degree=degree,
        coef0=coef0,
    )

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
