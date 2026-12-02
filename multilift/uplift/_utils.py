"""Shared utilities for uplift pipelines."""

import numpy as np
import pandas as pd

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
