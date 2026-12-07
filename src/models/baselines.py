
"""
Baseline models for morphological regression.

- Median
- Major Axis
- Feret
- Projected Length
- Sum of Lengths
"""

import numpy as np

from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import (
    check_array,
    check_is_fitted,
)


# ============================================================
# Common geometric baseline
# ============================================================

class GeometryBaseline(RegressorMixin, BaseEstimator):

    def __init__(self, columns=(0,)):
        self.columns = columns

    def _prepare_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        return check_array(X)

    def fit(self, X, y=None):

        X = self._prepare_X(X)

        columns = tuple(self.columns)

        if not columns:
            raise ValueError("Select at least one column.")

        for column in columns:

            if not isinstance(column, (int, np.integer)):
                raise ValueError("Column indices must be integers.")

            if not 0 <= column < X.shape[1]:
                raise ValueError(f"Invalid column index: {column}")

        self.columns_ = columns
        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X):

        check_is_fitted(self, "columns_")

        X = self._prepare_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimensions do not match.")

        return X[:, self.columns_].sum(axis=1)


# ============================================================
# Median baseline
# ============================================================

def Median():

    return DummyRegressor(strategy="median")


# ============================================================
# Major axis baseline
# ============================================================

def MajorAxis(column=0):

    return GeometryBaseline(columns=(column,))


# ============================================================
# Feret diameter baseline
# ============================================================

def Feret(column=0):

    return GeometryBaseline(columns=(column,))


# ============================================================
# Projected length baseline
# ============================================================

def ProjectedLength(column=0):

    return GeometryBaseline(columns=(column,))


# ============================================================
# Sum of anatomical lengths baseline
# ============================================================

def SumLengths(columns=(0, 1, 2)):

    return GeometryBaseline(columns=columns)


# ============================================================
# Default parameters
# ============================================================

DEFAULT_PARAMS = {
    "Median": {},
    "MajorAxis": {"column": 0},
    "Feret": {"column": 0},
    "ProjectedLength": {"column": 0},
    "SumLengths": {"columns": (0, 1, 2)},
}


PARAM_GRID = {
    name: {} for name in DEFAULT_PARAMS
}
