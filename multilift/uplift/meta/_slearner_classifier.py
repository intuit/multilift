"""S-Learner implementation for uplift classification."""

import logging
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.base import BaseEstimator

from multilift.exceptions import ModelNotFittedError
from multilift.typing import NDArray, PandasDF
from multilift.uplift.meta._tlearner import _to_numpy, _validate_sample_weight

_logger = logging.getLogger(__name__)


class SLearnerClassifier:
    """
    S-Learner for uplift classification.

    Trains one model per treatment group on ``[w, X]`` where ``w`` is a
    binary indicator (1 = treatment, 0 = control).  Uplift is estimated as
    ``P(Y=1|T=1,X) - P(Y=1|T=0,X)`` using ``predict_proba``.

    Parameters
    ----------
    control_name : str
        Name of the control group.
    learner : BaseEstimator
        Classifier template, deep-copied for each treatment group.
    """

    def __init__(self, control_name: str, learner: BaseEstimator) -> None:
        self.control_name = control_name
        self._learner = learner

        # Populated during fit
        self.t_groups: np.ndarray | None = None
        self._classes: dict[str, int] = {}
        self.models: dict[str, BaseEstimator] = {}

    @property
    def is_fitted(self) -> bool:
        """Whether the model has been fitted."""
        return self.t_groups is not None and len(self.models) > 0

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: NDArray,
        treatment: NDArray,
        target: NDArray,
        sample_weight: NDArray | None = None,
    ) -> "SLearnerClassifier":
        """
        Fit one model per treatment group on ``[w, X]``.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix.
        treatment : NDArray of shape (n_samples,)
            Treatment assignment vector.
        target : NDArray of shape (n_samples,)
            Binary outcome vector.
        sample_weight : NDArray of shape (n_samples,), optional
            Per-observation weights passed to each base learner. Must be
            non-negative and have one entry per sample.

        Returns
        -------
        self
        """
        X, treatment, target, sample_weight = _to_numpy(X, treatment, target, sample_weight)
        sample_weight = _validate_sample_weight(sample_weight, X.shape[0])

        self.t_groups = np.sort(np.unique(treatment[treatment != self.control_name]))
        self._classes = {group: i for i, group in enumerate(self.t_groups)}
        self.models = {}

        for group in self.t_groups:
            mask = (treatment == group) | (treatment == self.control_name)
            treatment_filt = treatment[mask]
            X_filt = X[mask]
            y_filt = target[mask]

            w = (treatment_filt == group).astype(int)
            X_new = np.hstack((w.reshape((-1, 1)), X_filt))

            model = deepcopy(self._learner)
            if sample_weight is not None:
                model.fit(X_new, y_filt, sample_weight=sample_weight[mask])
            else:
                model.fit(X_new, y_filt)
            self.models[group] = model

            _logger.info("Fitted S-learner classifier '%s' on %d observations.", group, mask.sum())

        return self

    def predict(self, X: NDArray, **_: Any) -> NDArray:
        """
        Predict treatment effects (uplift) using predicted probabilities.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix.

        Returns
        -------
        NDArray of shape (n_samples, n_treatments)
            Predicted uplift for each treatment group.
        """
        if not self.is_fitted:
            raise ModelNotFittedError("Model is not fitted. Call fit() first.")

        (X,) = _to_numpy(X)

        te = np.empty((X.shape[0], len(self.t_groups)))
        for i, group in enumerate(self.t_groups):
            model = self.models[group]
            X_control = np.hstack((np.zeros((X.shape[0], 1)), X))
            prob_c = model.predict_proba(X_control)[:, 1]

            X_treat = np.hstack((np.ones((X.shape[0], 1)), X))
            prob_t = model.predict_proba(X_treat)[:, 1]

            te[:, i] = prob_t - prob_c

        return te

    # ------------------------------------------------------------------
    # SHAP support
    # ------------------------------------------------------------------

    def get_shap_values(self, X: NDArray | PandasDF, **_: Any) -> dict[str, NDArray]:
        """
        Compute SHAP values for uplift directly from fitted models.

        For classifiers, ``TreeExplainer.shap_values()`` may return a list
        of arrays (one per class).  We use index ``[1]`` (positive class)
        for both treatment and control, then subtract.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Feature matrix (without the treatment indicator).

        Returns
        -------
        dict[str, NDArray]
            Mapping of treatment group name to SHAP value arrays of
            shape ``(n_samples, n_features)``.
        """
        if not self.is_fitted:
            raise ModelNotFittedError("Model is not fitted. Call fit() first.")

        (X,) = _to_numpy(X)

        shap_dict: dict[str, NDArray] = {}
        for group in self.t_groups:
            model = self.models[group]
            explainer = shap.TreeExplainer(model)

            X_treat = np.hstack((np.ones((X.shape[0], 1)), X))
            shap_t = explainer.shap_values(X_treat)
            if isinstance(shap_t, list):
                shap_t = shap_t[1]

            X_control = np.hstack((np.zeros((X.shape[0], 1)), X))
            shap_c = explainer.shap_values(X_control)
            if isinstance(shap_c, list):
                shap_c = shap_c[1]

            # Drop column 0 (treatment indicator), keep only feature columns
            shap_dict[group] = shap_t[:, 1:] - shap_c[:, 1:]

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
        max_display : int, optional
            Maximum number of features to display.
        show : bool, optional
            Whether to display the plot.
        save_dir : str or Path, optional
            Directory to save plots to.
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
