"""Shared protocol for the Weber's length models.

All three model notebooks import this module so that training data are cleaned
and predictions are scored in exactly the same way.

Rules
-----
* Training: fit on ``train_df[clean_training_rows(train_df)]``, computed separately
  for each fold (for the CNN: on the fit subset, before the inner validation split).
* Evaluation: always on all rows of the validation fold, and later of the test set.
* Selection: by mean CV MAE over the five folds. MedAE, RMSE and the median relative
  error are reported, not used to choose.
"""
import numpy as np
import pandas as pd

UNCERTAIN = r"assum|please check|\bweak\b"


def clean_training_rows(train_df, max_ratio=3.0):
    """Boolean mask of the rows to KEEP for fitting.

    Use on the training part of a fold only, never on validation or test rows.
    Removes specimens with an uncertain scale reading (OCR comment), a known
    disagreement with the manual scale (annotated specimens only), and points whose
    WL is more than ``max_ratio`` times off the log-log trend of WL against the
    projected thorax length in this training set (typically legends read without
    their decimal point).
    """
    uncertain = train_df["scale_comments"].str.contains(UNCERTAIN, case=False, na=False)
    disagree = train_df["scale_relative_error"].gt(0.10)
    x = np.log(train_df["projected_length_mm"])
    y = np.log(train_df["WL_mm"])
    a, b = np.polyfit(x[~uncertain], y[~uncertain], 1)
    outlier = (y - (a * x + b)).abs() > np.log(max_ratio)
    return (~(uncertain | disagree | outlier)).to_numpy()


def wl_scores(y_true, y_pred):
    """Common metrics, in mm and in percent."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = np.abs(y_pred - y_true)
    return {
        "MAE_mm": float(err.mean()),
        "MedAE_mm": float(np.median(err)),
        "RMSE_mm": float(np.sqrt(np.mean(err ** 2))),
        "MedRelErr_%": float(100 * np.median(err / y_true)),
    }


def safe_log(X):
    """log of strictly positive features, used for the log-log (power-law) variants.
    Defined here, not in a notebook, so that saved pipelines can be reloaded anywhere."""
    return np.log(np.clip(np.asarray(X, float), 1e-6, None))


# Column layout of the out-of-fold prediction files exchanged between the notebooks
PREDICTION_COLUMNS = ["specimen_id", "fold", "model", "variant", "prediction_mm"]