"""Default hyperparameters and settings shared across uplift models."""

DEFAULT_RANDOM_SEED = 42

DEFAULT_TOP_N_MODELS = 5

DEFAULT_PARAM_GRID = {
    "n_estimators": [100, 200, 300, 500, 1000],
    "max_depth": [4, 6, 8, 10, 12],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [31, 63, 127],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1],
    "reg_lambda": [0.0, 0.1],
    "min_child_samples": [10, 20],
}
