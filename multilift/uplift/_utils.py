"""Shared utilities for uplift pipelines."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, is_classifier

from multilift.typing import NDArray
from multilift.uplift.eval import compute_best_uplift


def _apply_threshold(
    tau: NDArray,
    recipe_names_arr: NDArray,
    control_name: str,
    threshold: float | dict[str, float],
) -> "pd.Series":
    """
    Return a ``policy`` Series based on *tau* and *threshold*.

    Parameters
    ----------
    tau : NDArray, shape (n, m)
        Predicted uplift matrix.
    recipe_names_arr : NDArray, shape (m,)
        Treatment names aligned with tau columns.
    control_name : str
        Label used when no treatment qualifies.
    threshold : float or dict[str, float]
        A single cutoff or per-recipe cutoffs.

    Returns
    -------
    pd.Series
        Policy assignments (treatment name or *control_name*).
    """
    if isinstance(threshold, dict):
        unknown = set(threshold) - set(recipe_names_arr)
        if unknown:
            raise ValueError(f"Unknown recipe names in threshold: {unknown}")
        if any(v < 0 for v in threshold.values()):
            raise ValueError("All threshold values must be non-negative.")

        cutoffs = np.array(
            [threshold.get(name, 0.0) for name in recipe_names_arr],
            dtype=np.float32,
        )
        eligible = tau >= cutoffs
        masked_tau = np.where(eligible, tau, -np.inf)
        any_eligible = eligible.any(axis=1)

        best_idx = np.argmax(masked_tau, axis=1)
        best_names = recipe_names_arr[best_idx]
        return pd.Series(
            np.where(any_eligible, best_names, control_name),
            name="policy",
        )

    if threshold < 0:
        raise ValueError("Threshold must be non-negative.")

    max_uplifts = compute_best_uplift(tau)
    best_idx = np.argmax(tau, axis=1)
    best_names = recipe_names_arr[best_idx]
    return pd.Series(
        np.where(max_uplifts > threshold, best_names, control_name),
        name="policy",
    )


def _validate_learners(
    learner: BaseEstimator | None,
    control_learner: BaseEstimator | None,
    treatment_learners: dict[str, BaseEstimator] | BaseEstimator | None,
    *,
    treatment_names: list[str],
    model_type: str,
    model_params: dict[str, Any],
    classifier: bool,
) -> None:
    """Check the scikit-learn estimators passed to a pipeline."""
    if learner is None and control_learner is None and treatment_learners is None:
        return

    if model_params:
        raise ValueError(
            f"{sorted(model_params)} are LightGBM parameters and cannot be combined with "
            "custom learners. Set parameters on the estimators instead."
        )

    if model_type != "T" and (control_learner is not None or treatment_learners is not None):
        raise ValueError("control_learner and treatment_learners require model_type='T'.")

    per_treatment = treatment_learners if isinstance(treatment_learners, dict) else None
    if per_treatment is not None:
        unknown = set(per_treatment) - set(treatment_names)
        if unknown:
            raise ValueError(f"treatment_learners has unknown treatments: {sorted(unknown)}")
        estimators = [learner, control_learner, *per_treatment.values()]
    else:
        estimators = [learner, control_learner, treatment_learners]

    for estimator in estimators:
        if estimator is None:
            continue
        name = type(estimator).__name__
        if classifier and not hasattr(estimator, "predict_proba"):
            raise TypeError(f"Classifier learners must implement predict_proba; {name} does not.")
        if not classifier and is_classifier(estimator):
            raise TypeError(f"UpliftRegressorPipeline needs a regressor; {name} is a classifier.")
