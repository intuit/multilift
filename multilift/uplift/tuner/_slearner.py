"""Hyperparameter tuner for S-Learner uplift models."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.model_selection import ParameterSampler

from multilift.constants import (
    DEFAULT_PARAM_GRID,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TOP_N_MODELS,
)
from multilift.exceptions import ModelNotFittedError
from multilift.typing import PandasDF, Series
from multilift.uplift.regressor import UpliftRegressorPipeline
from multilift.uplift.tuner._utils import (
    ScoringFn,
    TunerResult,
    qini_scorer,
    top_decile_scorer,
)

_logger = logging.getLogger(__name__)


class SLearnerTuner:
    """
    Hyperparameter tuner for S-Learner uplift models.

    This tuner tunes a single model that learns both control and treatment
    outcomes together. Unlike T-Learner, S-Learner uses a single set of
    hyperparameters for the entire model.

    Parameters
    ----------
    control_name : str
        Name of the control group.
    treatment_names : list[str]
        Names of the treatment groups.
    scoring : {"top_decile", "qini"} or callable, default="top_decile"
        Scoring metric. "top_decile" scores the observed uplift in the top decile of
        predicted uplift; "qini" uses Qini AUC. If callable, should have signature:
        `(tau, t, y, control_name, treatment_names) -> float`
    random_seed : int, optional
        Random seed for reproducibility.

    Examples
    --------
    >>> from multilift.datasets import make_uplift_data
    >>> data = make_uplift_data(4_000, outcome="continuous", random_state=0)
    >>> train, val = data.subset(range(2_000)), data.subset(range(2_000, 4_000))
    >>> tuner = SLearnerTuner("control", ["discount", "free_shipping", "loyalty_points"])
    >>> param_grid = {
    ...     "n_estimators": [20, 50],
    ...     "max_depth": [3, 5],
    ...     "learning_rate": [0.05, 0.1],
    ... }
    >>> result = tuner.tune(
    ...     train.X, train.t, train.y,
    ...     val.X, val.t, val.y,
    ...     param_grid=param_grid,
    ...     n_iter=2,
    ... )
    >>> sorted(result.best_params)
    ['learning_rate', 'max_depth', 'n_estimators']
    """

    def __init__(
        self,
        control_name: str,
        treatment_names: list[str],
        scoring: Literal["qini", "top_decile"] | ScoringFn = "top_decile",
        random_seed: int = DEFAULT_RANDOM_SEED,
    ):
        self.control_name = control_name
        self.treatment_names = treatment_names
        self.random_seed = random_seed

        self.tuner_result = None

        # Set up scoring function
        if scoring == "top_decile":
            self._scorer = top_decile_scorer
        elif scoring == "qini":
            self._scorer = qini_scorer
        elif callable(scoring):
            self._scorer = scoring
        else:
            raise ValueError(
                f"Unknown scoring metric: {scoring}. Use 'top_decile', 'qini' or a callable."
            )

    def _evaluate(
        self,
        pipeline: UpliftRegressorPipeline,
        X: PandasDF,
        t: Series,
        y: Series,
    ) -> float:
        """Evaluate pipeline and return score."""
        tau = pipeline.predict(X).to_numpy(dtype=np.float32)
        return self._scorer(tau, t, y, self.control_name, tuple(self.treatment_names))

    def _train_and_score(
        self,
        params: dict[str, Any],
        X_train: PandasDF,
        t_train: Series,
        y_train: Series,
        X_val: PandasDF,
        t_val: Series,
        y_val: Series,
        keep_cols: list[str] | None = None,
        drop_cols: list[str] | None = None,
    ) -> float:
        """Train a model with given parameters and return validation score."""
        try:
            pipeline = UpliftRegressorPipeline(
                self.control_name,
                *self.treatment_names,
                keep_cols=keep_cols,
                drop_cols=drop_cols,
                random_seed=self.random_seed,
                model_type="S",
                **params,
            )
            pipeline.fit(X_train, t_train, y_train)
            return self._evaluate(pipeline, X_val, t_val, y_val)
        except Exception:
            _logger.exception("Training failed with params %s:", params)
            return -np.inf

    def _sample_params(
        self,
        param_grid: dict[str, list[Any]] | None,
        n_iter: int,
    ) -> list[dict[str, Any]]:
        """Sample parameter combinations for tuning."""
        grid = param_grid or DEFAULT_PARAM_GRID.copy()

        rng = np.random.RandomState(self.random_seed)
        return list(ParameterSampler(grid, n_iter=n_iter, random_state=rng))

    def tune(
        self,
        X_train: PandasDF,
        t_train: Series,
        y_train: Series,
        X_val: PandasDF,
        t_val: Series,
        y_val: Series,
        param_grid: dict[str, list[Any]] | None = None,
        n_iter: int = 20,
        keep_cols: list[str] | None = None,
        drop_cols: list[str] | None = None,
        verbose: bool = True,
    ) -> TunerResult:
        """
        Tune hyperparameters using random search.

        Parameters
        ----------
        X_train : PandasDF
            Training features.
        t_train : Series
            Training treatment assignments.
        y_train : Series
            Training outcomes.
        X_val : PandasDF
            Validation features.
        t_val : Series
            Validation treatment assignments.
        y_val : Series
            Validation outcomes.
        param_grid : dict[str, list], optional
            Parameter grid for the S-Learner model.
            If not provided, a default grid is used.
        n_iter : int, default=20
            Number of parameter combinations to try.
        keep_cols : list[str], optional
            Columns to keep during preprocessing.
        drop_cols : list[str], optional
            Columns to drop during preprocessing.
        verbose : bool, default=True
            Whether to log progress.

        Returns
        -------
        TunerResult
            Object containing the best parameters, best score, and all results.
        """
        param_samples = self._sample_params(param_grid, n_iter)

        results: list[dict[str, Any]] = []
        best_score = -np.inf
        best_params: dict[str, Any] = {}

        for i, params in enumerate(param_samples):
            score = self._train_and_score(
                params,
                X_train,
                t_train,
                y_train,
                X_val,
                t_val,
                y_val,
                keep_cols=keep_cols,
                drop_cols=drop_cols,
            )

            results.append(
                {
                    "params": dict(params),
                    "score": score,
                }
            )

            if score > best_score:
                best_score = score
                best_params = dict(params)
                if verbose:
                    _logger.info("Iter %d/%d: New best score: %.4f", i + 1, n_iter, score)
            elif verbose:
                _logger.info("Iter %d/%d: Score: %.4f", i + 1, n_iter, score)

        if verbose:
            _logger.info("Best score: %.4f", best_score)

        self.tuner_result = TunerResult(
            best_params=best_params, best_score=best_score, all_results=results
        )
        return self.tuner_result

    def fit_best(
        self,
        X_train: PandasDF,
        t_train: Series,
        y_train: Series,
        keep_cols: list[str] | None = None,
        drop_cols: list[str] | None = None,
    ) -> UpliftRegressorPipeline:
        """
        Fit a pipeline with the best parameters found during tuning.

        Parameters
        ----------
        X_train : PandasDF
            Training features.
        t_train : Series
            Training treatment assignments.
        y_train : Series
            Training outcomes.
        keep_cols : list[str], optional
            Columns to keep during preprocessing.
        drop_cols : list[str], optional
            Columns to drop during preprocessing.

        Returns
        -------
        UpliftRegressorPipeline
            Fitted pipeline with the best parameters.
        """
        pipeline = UpliftRegressorPipeline(
            self.control_name,
            *self.treatment_names,
            keep_cols=keep_cols,
            drop_cols=drop_cols,
            random_seed=self.random_seed,
            model_type="S",
            **self.tuner_result.best_params,
        )
        pipeline.fit(X_train, t_train, y_train)
        return pipeline

    def fit_model_at_index(
        self,
        idx: int,
        X_train: PandasDF,
        t_train: Series,
        y_train: Series,
        keep_cols: Sequence[str] | None = None,
        drop_cols: Sequence[str] | None = None,
    ) -> UpliftRegressorPipeline:
        """
        Fit a pipeline with the parameters at the given rank found during tuning.

        Parameters
        ----------
        idx : int
            Index of the model to fit (ordered by score descending).
        X_train : PandasDF
            Training features.
        t_train : Series
            Training treatment assignments.
        y_train : Series
            Training outcomes.
        keep_cols : Sequence[str], optional
            Columns to keep during preprocessing.
        drop_cols : Sequence[str], optional
            Columns to drop during preprocessing.

        Returns
        -------
        UpliftRegressorPipeline
            Fitted pipeline with the selected parameters.
        """
        if idx < 0 or idx >= DEFAULT_TOP_N_MODELS:
            raise ValueError(
                f"Index out of range. Must be between 0 and {DEFAULT_TOP_N_MODELS - 1}. Got {idx}."
            )

        if self.tuner_result is None:
            raise ModelNotFittedError("Tuner result is not set. Call tune() first.")

        result = self.tuner_result.top_n(DEFAULT_TOP_N_MODELS)[idx]
        params = result.get("params", {})

        _logger.info("Fitting model %d with params: %s", idx, params)

        pipeline = UpliftRegressorPipeline(
            self.control_name,
            *self.treatment_names,
            keep_cols=keep_cols,
            drop_cols=drop_cols,
            random_seed=self.random_seed,
            model_type="S",
            **params,
        )
        return pipeline.fit(X_train, t=t_train, y=y_train)

    def save(self, filepath: str | Path) -> Path:
        """
        Save the tuner state to disk.

        Persists the tuner configuration and ``tuner_result`` so that
        ``fit_best`` / ``fit_model_at_index`` can be called after loading
        without re-running ``tune``.

        Parameters
        ----------
        filepath : str or Path
            Destination path. A ``.joblib`` extension is added if absent.

        Returns
        -------
        Path
            The path the file was written to.

        Raises
        ------
        ModelNotFittedError
            If ``tune`` has not been called yet.
        """
        if self.tuner_result is None:
            raise ModelNotFittedError("Nothing to save. Call tune() first.")

        filepath = Path(filepath)
        if not filepath.suffix:
            filepath = filepath.with_suffix(".joblib")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        import joblib

        state = {
            "control_name": self.control_name,
            "treatment_names": self.treatment_names,
            "random_seed": self.random_seed,
            "tuner_result": self.tuner_result,
        }
        joblib.dump(state, filepath)
        _logger.info("Saved SLearnerTuner state to %s", filepath)
        return filepath

    @classmethod
    def load(cls, filepath: str | Path) -> "SLearnerTuner":
        """
        Load a previously saved tuner state from disk.

        The returned instance has ``tuner_result`` populated so
        ``fit_best`` / ``fit_model_at_index`` work immediately.

        Parameters
        ----------
        filepath : str or Path
            Path to the saved tuner file.

        Returns
        -------
        SLearnerTuner
            Reconstructed tuner with results ready.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Tuner file not found: {filepath}")

        import joblib

        state = joblib.load(filepath)
        tuner = cls(
            control_name=state["control_name"],
            treatment_names=state["treatment_names"],
            random_seed=state.get("random_seed", DEFAULT_RANDOM_SEED),
        )
        tuner.tuner_result = state["tuner_result"]
        _logger.info("Loaded SLearnerTuner state from %s", filepath)
        return tuner
