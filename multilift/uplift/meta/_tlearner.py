"""T-Learner implementation for uplift regression."""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, clone

from multilift.exceptions import ModelNotFittedError
from multilift.typing import NDArray, PandasDF

_logger = logging.getLogger(__name__)


def _to_numpy(*arrays: pd.DataFrame | pd.Series | NDArray | None) -> tuple[NDArray | None, ...]:
    """Convert pandas objects to numpy arrays, passing through None and NDArray."""
    return tuple(a.to_numpy() if isinstance(a, pd.DataFrame | pd.Series) else a for a in arrays)


def _validate_sample_weight(sample_weight: NDArray | None, n_samples: int) -> NDArray | None:
    """Validate sample weights and return them as a 1-D float array."""
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=float)
    if weights.ndim != 1 or weights.shape[0] != n_samples:
        raise ValueError(
            f"sample_weight must be 1-D with length {n_samples}, got shape {weights.shape}."
        )
    if not np.all(np.isfinite(weights)):
        raise ValueError("sample_weight must contain only finite values.")
    if np.any(weights < 0):
        raise ValueError("sample_weight must be non-negative.")
    return weights


class TLearnerRegressor:
    """
    T-Learner for uplift regression with per-treatment learner support.

    Trains a single control outcome model and one treatment outcome model
    per treatment group. Uplift is estimated as
    ``E[Y|X, T=t] - E[Y|X, T=control]``.

    Supports independent learners (and therefore independent hyperparameters)
    per treatment group, rather than cloning a single learner template across
    all groups.

    A single control model is trained once on all control observations,
    yielding ``1 + n_treatments`` models total (e.g. 5 models for
    4 treatments and 1 control).

    Parameters
    ----------
    control_name : str
        Name of the control group.
    learner : BaseEstimator, optional
        Default learner template, cloned for any group that does not have
        an explicit override. At least ``learner`` or both
        ``control_learner`` and ``treatment_learners`` must be provided.
    control_learner : BaseEstimator, optional
        Learner for the control model. Overrides ``learner`` for control.
    treatment_learners : dict[str, BaseEstimator] or BaseEstimator, optional
        If a single estimator, cloned for every treatment group.
        If a dict, keys must match the treatment names discovered during
        ``fit``. Missing keys fall back to ``learner``.

    Raises
    ------
    ValueError
        If neither ``learner`` nor the combination of ``control_learner``
        and ``treatment_learners`` is provided.

    Examples
    --------
    Shared learner (same hyperparameters for all models):

    >>> from lightgbm import LGBMRegressor
    >>> model = TLearnerRegressor(
    ...     control_name="control",
    ...     learner=LGBMRegressor(n_estimators=200),
    ... )

    Per-treatment independent hyperparameters:

    >>> model = TLearnerRegressor(
    ...     control_name="control",
    ...     control_learner=LGBMRegressor(n_estimators=200, max_depth=6),
    ...     treatment_learners={
    ...         "T1": LGBMRegressor(n_estimators=100, max_depth=4),
    ...         "T2": LGBMRegressor(n_estimators=300, max_depth=8),
    ...     },
    ... )
    """

    def __init__(
        self,
        control_name: str,
        learner: BaseEstimator | None = None,
        control_learner: BaseEstimator | None = None,
        treatment_learners: dict[str, BaseEstimator] | BaseEstimator | None = None,
    ) -> None:
        if learner is None and (control_learner is None or treatment_learners is None):
            raise ValueError(
                "Provide either `learner` (shared template) or both "
                "`control_learner` and `treatment_learners`."
            )

        self.control_name = control_name
        self._learner = learner
        self._control_learner = control_learner
        self._treatment_learners = treatment_learners

        # Populated during fit
        self._t_groups: np.ndarray | None = None
        self._classes: dict[str, int] = {}
        self.model_c: BaseEstimator | None = None
        self.models_t: dict[str, BaseEstimator] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def t_groups(self) -> np.ndarray:
        """Sorted array of treatment group names."""
        if self._t_groups is None:
            raise ModelNotFittedError("Model is not fitted. Call fit() first.")
        return self._t_groups

    @property
    def is_fitted(self) -> bool:
        """Whether the model has been fitted."""
        return self._t_groups is not None and self.model_c is not None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_control_learner(self) -> BaseEstimator:
        """Return a fresh (unfitted) control learner."""
        template = self._control_learner or self._learner
        return clone(template)

    def _resolve_treatment_learner(self, group: str) -> BaseEstimator:
        """Return a fresh (unfitted) treatment learner for *group*."""
        if isinstance(self._treatment_learners, dict):
            if group in self._treatment_learners:
                return clone(self._treatment_learners[group])
            if self._learner is not None:
                return clone(self._learner)
            raise ValueError(
                f"No learner found for treatment group '{group}'. "
                "Provide it in `treatment_learners` or set a default `learner`."
            )

        template = self._treatment_learners or self._learner
        return clone(template)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: NDArray,
        treatment: NDArray,
        target: NDArray,
        sample_weight: NDArray | None = None,
    ) -> "TLearnerRegressor":
        """
        Fit one control model and one treatment model per group.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix.
        treatment : NDArray of shape (n_samples,)
            Treatment assignment vector.
        target : NDArray of shape (n_samples,)
            Outcome vector.
        sample_weight : NDArray of shape (n_samples,), optional
            Per-observation weights passed to each base learner. Must be
            non-negative and have one entry per sample.

        Returns
        -------
        self
        """
        X, treatment, target, sample_weight = _to_numpy(X, treatment, target, sample_weight)
        sample_weight = _validate_sample_weight(sample_weight, X.shape[0])

        self._t_groups = np.sort(np.unique(treatment[treatment != self.control_name]))
        self._classes = {group: i for i, group in enumerate(self._t_groups)}

        # Single control model trained on all control observations
        control_mask = treatment == self.control_name
        self.model_c = self._resolve_control_learner()
        if sample_weight is not None:
            self.model_c.fit(
                X[control_mask], target[control_mask], sample_weight=sample_weight[control_mask]
            )
        else:
            self.model_c.fit(X[control_mask], target[control_mask])
        _logger.info("Fitted control model on %d observations.", control_mask.sum())

        # One treatment model per group
        self.models_t = {}
        for group in self._t_groups:
            treatment_mask = treatment == group
            self.models_t[group] = self._resolve_treatment_learner(group)
            if sample_weight is not None:
                self.models_t[group].fit(
                    X[treatment_mask],
                    target[treatment_mask],
                    sample_weight=sample_weight[treatment_mask],
                )
            else:
                self.models_t[group].fit(X[treatment_mask], target[treatment_mask])
            _logger.info(
                "Fitted treatment model '%s' on %d observations.",
                group,
                treatment_mask.sum(),
            )

        return self

    def predict(self, X: NDArray, **_) -> NDArray:
        """
        Predict treatment effects (uplift).

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix.

        Returns
        -------
        NDArray of shape (n_samples, n_treatments)
            Predicted uplift for each treatment group.
            Column order matches ``self.t_groups``.
        """
        if not self.is_fitted:
            raise ModelNotFittedError("Model is not fitted. Call fit() first.")

        (X,) = _to_numpy(X)

        yhat_c = self.model_c.predict(X)

        tau = np.empty((X.shape[0], len(self._t_groups)))
        for i, group in enumerate(self._t_groups):
            tau[:, i] = self.models_t[group].predict(X) - yhat_c

        return tau

    # ------------------------------------------------------------------
    # SHAP support
    # ------------------------------------------------------------------

    def get_shap_values(self, X: NDArray | PandasDF, **_: Any) -> dict[str, NDArray]:
        """Compute SHAP values for uplift via control/treatment subtraction.

        Uses the actual fitted models (no surrogate). This is exact for
        tree-based learners via ``shap.TreeExplainer``.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix.

        Returns
        -------
        dict[str, NDArray]
            Mapping of treatment group name to SHAP value arrays of
            shape ``(n_samples, n_features)``.
        """
        if not self.is_fitted:
            raise ModelNotFittedError("Model is not fitted. Call fit() first.")

        (X,) = _to_numpy(X)

        shap_c = shap.TreeExplainer(self.model_c).shap_values(X)

        shap_dict: dict[str, NDArray] = {}
        for group in self._t_groups:
            shap_t = shap.TreeExplainer(self.models_t[group]).shap_values(X)
            shap_dict[group] = shap_t - shap_c

        return shap_dict

    def plot_shap_values(
        self,
        X: NDArray | PandasDF,
        features: list[str] | None = None,
        shap_dict: dict[str, NDArray] | None = None,
        max_display: int = 15,
        show: bool = True,
        save_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Plot SHAP summary plots for uplift per treatment group.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix (used for coloring the summary plot).
        features : list[str], optional
            Feature names for display.
        shap_dict : dict[str, NDArray], optional
            Pre-computed SHAP values from ``get_shap_values``.
            If None, they are computed automatically.
        max_display : int, optional
            Maximum number of features to display.
        show : bool, optional
            Whether to display the plot.
        save_dir : str or Path, optional
            Directory to save plots to. Files are named
            ``shap_{group}.png``. If None, plots are only displayed.
        **kwargs
            Passed to ``shap.plots.beeswarm``.
        """
        (X,) = _to_numpy(X)

        if shap_dict is None:
            shap_dict = self.get_shap_values(X)

        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

        for group, values in shap_dict.items():
            explanation = shap.Explanation(
                values=values,
                data=X,
                feature_names=features,
            )
            plt.figure()
            shap.plots.beeswarm(
                explanation,
                max_display=max_display,
                show=False,
                **kwargs,
            )
            plt.title(f"Uplift SHAP — {group}")
            plt.tight_layout()
            if save_dir is not None:
                filepath = save_dir / f"shap_{group}.png"
                plt.savefig(filepath, dpi=150, bbox_inches="tight")
                _logger.info("Saved SHAP plot to %s", filepath)
            if show:
                plt.show()
