
"""
Configurable TabPFN model for morphological regression.
"""

from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


DEFAULT_PARAMS = {
    "version": "V3_5_FAST",
    "n_estimators": 4,
    "device": "auto",
    "random_state": 42,
    "fit_mode": "fit_preprocessors",
    "inference_precision": "auto",
    "memory_saving_mode": "auto",
    "ignore_pretraining_limits": False,
    "softmax_temperature": 0.9,
    "average_before_softmax": False,
    "standardize": False,
    "inference_config": None,
}


PARAM_GRID = {
    "n_estimators": [2, 4, 8],
}


def TabPFN(
    version="V3_5_FAST",
    n_estimators=4,
    device="auto",
    random_state=42,
    fit_mode="fit_preprocessors",
    inference_precision="auto",
    memory_saving_mode="auto",
    ignore_pretraining_limits=False,
    softmax_temperature=0.9,
    average_before_softmax=False,
    standardize=False,
    inference_config=None,
):

    # Resolve model version
    if isinstance(version, str):

        try:
            version = ModelVersion[version]

        except KeyError:
            raise ValueError(
                f"Unknown TabPFN version: {version}"
            )

    # Initialize pretrained foundation model
    model = TabPFNRegressor.create_default_for_version(
        version,
        n_estimators=n_estimators,
        device=device,
        random_state=random_state,
        fit_mode=fit_mode,
        inference_precision=inference_precision,
        memory_saving_mode=memory_saving_mode,
        ignore_pretraining_limits=ignore_pretraining_limits,
        softmax_temperature=softmax_temperature,
        average_before_softmax=average_before_softmax,
        inference_config=inference_config,
    )

    if standardize:

        return make_pipeline(
            StandardScaler(),
            model,
        )

    return model
