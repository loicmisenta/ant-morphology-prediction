"""
Central model registry.
"""

from importlib import import_module
from copy import deepcopy


# ============================================================
# Model registry
# ============================================================

MODEL_REGISTRY = {

    # Baselines
    "Median": (
        "baselines", "Median", "tabular"
    ),
    "MajorAxis": (
        "baselines", "MajorAxis", "tabular"
    ),
    "Feret": (
        "baselines", "Feret", "tabular"
    ),
    "ProjectedLength": (
        "baselines", "ProjectedLength", "tabular"
    ),
    "SumLengths": (
        "baselines", "SumLengths", "tabular"
    ),

    # Regression
    "LinearRegression": (
        "regression.linear", "LinearRegression", "tabular"
    ),
    "Ridge": (
        "regression.ridge", "Ridge", "tabular"
    ),
    "ElasticNet": (
        "regression.elasticnet", "ElasticNet", "tabular"
    ),
    "Huber": (
        "regression.huber", "Huber", "tabular"
    ),
    "SVR": (
        "regression.svr", "SVR", "tabular"
    ),
    "KernelRidge": (
        "regression.kernel_ridge", "KernelRidge", "tabular"
    ),
    "KNN": (
        "regression.knn", "KNN", "tabular"
    ),

    # Trees
    "RandomForest": (
        "trees.random_forest", "RandomForest", "tabular"
    ),
    "ExtraTrees": (
        "trees.extra_trees", "ExtraTrees", "tabular"
    ),
    "GradientBoosting": (
        "trees.gradient_boosting", "GradientBoosting", "tabular"
    ),
    "HistGradientBoosting": (
        "trees.hist_gradient_boosting",
        "HistGradientBoosting",
        "tabular",
    ),

    # Neural networks
    "MLP": (
        "neural.mlp", "MLP", "tabular"
    ),
    "MaskCNN": (
        "neural.mask_cnn", "MaskCNN", "mask"
    ),
    "ResNet18": (
        "neural.resnet18", "ResNet18", "photo"
    ),

    # Foundation models
    "TabPFN": (
        "foundation.tabpfn", "TabPFN", "tabular"
    ),
}


# Historical log-log variants are separate registry entries: existing defaults stay intact.
LOG_LOG_MODELS = {
    "LinearRegressionLogLog": "LinearRegression",
    "HuberLogLog": "Huber",
    "SVRLogLog": "SVR",
    "ExtraTreesLogLog": "ExtraTrees",
    "GradientBoostingLogLog": "GradientBoosting",
}
MODEL_REGISTRY.update({
    name: ("regression.log_log", name, "tabular") for name in LOG_LOG_MODELS
})

BASELINE_MODELS = [
    "Median",
    "MajorAxis",
    "Feret",
    "ProjectedLength",
    "SumLengths",
]


REGRESSION_MODELS = [
    "LinearRegression",
    "Ridge",
    "ElasticNet",
    "Huber",
    "SVR",
    "KernelRidge",
    "KNN",
    "LinearRegressionLogLog",
    "HuberLogLog",
    "SVRLogLog",
]


TREE_MODELS = [
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "HistGradientBoosting",
    "ExtraTreesLogLog",
    "GradientBoostingLogLog",
]


NEURAL_MODELS = [
    "MLP",
    "MaskCNN",
    "ResNet18",
]


FOUNDATION_MODELS = [
    "TabPFN",
]


MODEL_GROUPS = {
    "baselines": BASELINE_MODELS,
    "regression": REGRESSION_MODELS,
    "trees": TREE_MODELS,
    "neural": NEURAL_MODELS,
    "foundation": FOUNDATION_MODELS,
}


# ============================================================
# Load model module
# ============================================================

def get_model_module(name):

    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}")

    module_path, _, _ = MODEL_REGISTRY[name]

    return import_module(
        f"..models.{module_path}",
        package=__package__,
    )


# ============================================================
# Model configuration
# ============================================================

def get_default_params(name):

    if name in LOG_LOG_MODELS:
        return get_default_params(LOG_LOG_MODELS[name])

    module = get_model_module(name)

    params = module.DEFAULT_PARAMS

    if name in BASELINE_MODELS:
        params = params[name]

    return deepcopy(params)


def get_param_grid(name):

    if name in LOG_LOG_MODELS:
        return get_param_grid(LOG_LOG_MODELS[name])

    module = get_model_module(name)

    grid = module.PARAM_GRID

    if name in BASELINE_MODELS:
        grid = grid[name]

    return deepcopy(grid)


# ============================================================
# Create model
# ============================================================

def create_model(name, **params):

    module = get_model_module(name)

    _, constructor_name, _ = MODEL_REGISTRY[name]

    constructor = getattr(
        module,
        constructor_name,
    )

    configuration = get_default_params(name)

    configuration.update(params)

    return constructor(**configuration)


# ============================================================
# Model properties
# ============================================================

def get_modality(name):

    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}")

    return MODEL_REGISTRY[name][2]


def requires_inner_validation(name):

    return name in NEURAL_MODELS


def list_models(group=None):

    if group is None:
        return list(MODEL_REGISTRY)

    if group not in MODEL_GROUPS:
        raise ValueError(f"Unknown group: {group}")

    return list(MODEL_GROUPS[group])
