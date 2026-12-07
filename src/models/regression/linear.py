"""
Linear Regression model.
"""

from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "fit_intercept": True,
    "positive": False,
    "standardize": True,
    "n_jobs": None,
}


PARAM_GRID = {}


def LinearRegression(
    fit_intercept=True,
    positive=False,
    standardize=True,
    n_jobs=None,
):
    model = SklearnLinearRegression(
        fit_intercept=fit_intercept,
        positive=positive,
        n_jobs=n_jobs,
    )

    if standardize:
        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
