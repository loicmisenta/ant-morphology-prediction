"""Historical Task 1/2 log-log regressors; predictions remain in millimetres."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from .ridge import safe_log
from .linear import LinearRegression
from .huber import Huber
from .svr import SVR
from ..trees.extra_trees import ExtraTrees
from ..trees.gradient_boosting import GradientBoosting


def _wrap(estimator):
    return TransformedTargetRegressor(
        regressor=make_pipeline(FunctionTransformer(safe_log), estimator),
        func=np.log, inverse_func=np.exp,
    )


def LinearRegressionLogLog(**params):
    return _wrap(LinearRegression(**params))


def HuberLogLog(**params):
    return _wrap(Huber(**params))


def SVRLogLog(**params):
    return _wrap(SVR(**params))


def ExtraTreesLogLog(**params):
    return _wrap(ExtraTrees(**params))


def GradientBoostingLogLog(**params):
    return _wrap(GradientBoosting(**params))
