"""Hyperparameter tuner for T-Learner uplift models."""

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


class TLearnerTuner:
    """
    Hyperparameter tuner for T-Learner uplift models.

    This tuner always tunes control and treatment models independently,
    allowing the best model to have different hyperparameters for each.
    You can provide a single param_grid (sampled independently for both)
    or separate grids for control and treatment.

    Parameters
    ----------
    control_name : str
        Name of the control group.
    treatment_names : list[str]
        Names of the treatment groups.
    scoring_treatment_names : list[str], optional
        Names of the treatment groups to score on.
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
    >>> tuner = TLearnerTuner("control", ["discount", "free_shipping", "loyalty_points"])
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
    ['control_learner_params', 'treatment_learner_params']
    """

    def __init__(
        self,
        control_name: str,
        treatment_names: list[str],
        scoring_treatment_names: list[str] | None = None,
        scoring: Literal["qini", "top_decile"] | ScoringFn = "top_decile",
        random_seed: int = DEFAULT_RANDOM_SEED,
    ):
        self.control_name = control_name
        self.treatment_names = treatment_names
        self.scoring_treatment_names = scoring_treatment_names or treatment_names.copy()

        if set(self.scoring_treatment_names) - set(self.treatment_names):
            raise ValueError("scoring_treatment_names must be a subset of treatment_names")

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
        if self.treatment_names == self.scoring_treatment_names:
            tau = pipeline.predict(X).to_numpy(dtype=np.float32)
        else:
            treatment_idxs = [
                self.treatment_names.index(name) for name in self.scoring_treatment_names
            ]
            _logger.info(
                "Scoring with treatment names: %s, indices: %s",
                self.scoring_treatment_names,
                treatment_idxs,
            )
            # Select only the rows with treatment in treatment_names

            allowed_recipes = [self.control_name, *self.scoring_treatment_names]

            tau = pipeline.predict(
                X[t.isin(allowed_recipes)], treatment_indices=treatment_idxs
            ).to_numpy(dtype=np.float32)

            return self._scorer(
                tau,
                t[t.isin(allowed_recipes)],
                y[t.isin(allowed_recipes)],
                self.control_name,
                self.scoring_treatment_names,
            )
        return self._scorer(tau, t, y, self.control_name, self.scoring_treatment_names)

    def _train_and_score(
        self,
        control_params: dict[str, Any],
        treatment_params: dict[str, Any] | dict[str, dict[str, Any]],
        X_train: PandasDF,
        t_train: Series,
        y_train: Series,
        X_val: PandasDF,
        t_val: Series,
        y_val: Series,
        keep_cols: Sequence[str] | None = None,
        drop_cols: Sequence[str] | None = None,
    ) -> float:
        """Train a model with given parameters and return validation score."""
        try:
            pipeline = UpliftRegressorPipeline(
                self.control_name,
                *self.treatment_names,
                keep_cols=keep_cols,
                drop_cols=drop_cols,
                random_seed=self.random_seed,
                model_type="T",
                control_learner_params=control_params,
                treatment_learner_params=treatment_params,
            )
            pipeline.fit(X_train, t_train, y_train)
            return self._evaluate(pipeline, X_val, t_val, y_val)
        except Exception as e:
            _logger.warning("Training failed with params %s: %s", control_params, e)
            return -np.inf

    def _sample_params(
        self,
        param_grid: dict[str, list[Any]] | None,
        control_param_grid: dict[str, list[Any]] | None,
        treatment_param_grid: dict[str, list[Any]] | None,
        n_iter: int,
        independent_treatments: bool = False,
    ) -> list[tuple[dict[str, Any], dict[str, Any] | dict[str, dict[str, Any]]]]:
        """
        Sample parameter combinations for tuning.

        Parameters
        ----------
        param_grid : dict, optional
            Shared grid for control and treatment models.
        control_param_grid : dict, optional
            Grid for control model only.
        treatment_param_grid : dict, optional
            Grid for treatment models.
        n_iter : int
            Number of parameter combinations to sample.
        independent_treatments : bool
            If True, sample independently for each treatment group,
            returning a dict-of-dicts for treatment params.
        """
        if param_grid is not None:
            ctrl_grid = param_grid
            treat_grid = param_grid
        else:
            ctrl_grid = control_param_grid or DEFAULT_PARAM_GRID.copy()
            treat_grid = treatment_param_grid or DEFAULT_PARAM_GRID.copy()

        if ctrl_grid is None:
            ctrl_grid = DEFAULT_PARAM_GRID.copy()
        if treat_grid is None:
            treat_grid = DEFAULT_PARAM_GRID.copy()

        rng = np.random.RandomState(self.random_seed)
        ctrl_samples = list(ParameterSampler(ctrl_grid, n_iter=n_iter, random_state=rng))

        if not independent_treatments:
            treat_samples = list(ParameterSampler(treat_grid, n_iter=n_iter, random_state=rng))
            return list(zip(ctrl_samples, treat_samples))

        # Independent: sample separately for each treatment group
        treatment_samples = {
            name: list(ParameterSampler(treat_grid, n_iter=n_iter, random_state=rng))
            for name in self.treatment_names
        }

        # ParameterSampler may return fewer than n_iter if the space is small
        effective_n = min(
            len(ctrl_samples),
            *(len(s) for s in treatment_samples.values()),
        )
        per_treatment: list[dict[str, dict[str, Any]]] = [
            {name: treatment_samples[name][i] for name in self.treatment_names}
            for i in range(effective_n)
        ]

        return list(zip(ctrl_samples[:effective_n], per_treatment))

    def tune(
        self,
        X_train: PandasDF,
        t_train: Series,
        y_train: Series,
        X_val: PandasDF,
        t_val: Series,
        y_val: Series,
        param_grid: dict[str, list[Any]] | None = None,
        control_param_grid: dict[str, list[Any]] | None = None,
        treatment_param_grid: dict[str, list[Any]] | None = None,
        n_iter: int = 20,
        independent_treatments: bool = False,
        keep_cols: Sequence[str] | None = None,
        drop_cols: Sequence[str] | None = None,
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
            Shared parameter grid for both control and treatment models.
            If provided, control_param_grid and treatment_param_grid are ignored.
        control_param_grid : dict[str, list], optional
            Parameter grid for control model only.
        treatment_param_grid : dict[str, list], optional
            Parameter grid for treatment model only.
        n_iter : int, default=20
            Number of parameter combinations to try.
        independent_treatments : bool, default=False
            If True, hyperparameters are sampled independently for each
            treatment group, allowing every treatment model to have its own
            configuration. If False, a single set of treatment parameters
            is shared across all treatment models.
        keep_cols : Sequence[str], optional
            Columns to keep during preprocessing.
        drop_cols : Sequence[str], optional
            Columns to drop during preprocessing.
        verbose : bool, default=True
            Whether to log progress.

        Returns
        -------
        TunerResult
            Object containing the best parameters, best score, and all results.

        Notes
        -----
        Control and treatment models are always tuned independently, even when
        using a shared ``param_grid``. This allows the best model to have
        different hyperparameters for control vs treatment.

        When ``independent_treatments=True``, treatment parameters in the
        results are stored as a dict-of-dicts keyed by treatment name,
        and the pipeline receives per-treatment learner configurations.

        If no grids are provided, a default grid is used for both.
        """
        param_pairs = self._sample_params(
            param_grid,
            control_param_grid,
            treatment_param_grid,
            n_iter,
            independent_treatments=independent_treatments,
        )

        results: list[dict[str, Any]] = []
        best_score = -np.inf
        best_params: dict[str, Any] = {}

        for i, (ctrl_params, treat_params) in enumerate(param_pairs):
            score = self._train_and_score(
                ctrl_params,
                treat_params,
                X_train,
                t_train,
                y_train,
                X_val,
                t_val,
                y_val,
                keep_cols=keep_cols,
                drop_cols=drop_cols,
            )

            # Normalize treat_params for storage
            if isinstance(treat_params, dict) and all(
                isinstance(v, dict) for v in treat_params.values()
            ):
                stored_treat = {k: dict(v) for k, v in treat_params.items()}
            else:
                stored_treat = dict(treat_params)

            results.append(
                {
                    "control_params": dict(ctrl_params),
                    "treatment_params": stored_treat,
                    "score": score,
                }
            )

            if score > best_score:
                best_score = score
                best_params = {
                    "control_learner_params": dict(ctrl_params),
                    "treatment_learner_params": stored_treat,
                }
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
        keep_cols: Sequence[str] | None = None,
        drop_cols: Sequence[str] | None = None,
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
        keep_cols : Sequence[str], optional
            Columns to keep during preprocessing.
        drop_cols : Sequence[str], optional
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
            model_type="T",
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
        Fit a pipeline with the best parameters for the given index found during tuning.

        Parameters
        ----------
        idx : int
            Index of the model to fit. (Ordered by score descending)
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
        """
        if idx < 0 or idx >= DEFAULT_TOP_N_MODELS:
            raise ValueError(
                f"Index out of range. Must be between 0 and {DEFAULT_TOP_N_MODELS - 1}. Got {idx}."
            )

        if self.tuner_result is None:
            raise ModelNotFittedError("Tuner result is not set. Call tune() first.")

        params = self.tuner_result.top_n(DEFAULT_TOP_N_MODELS)[idx]
        control_params = params.get("control_params", {})
        treatment_params = params.get("treatment_params", {})

        _logger.info(
            "Fitting model %d with control params: %s and treatment params: %s",
            idx,
            control_params,
            treatment_params,
        )

        pipeline = UpliftRegressorPipeline(
            self.control_name,
            *self.treatment_names,
            keep_cols=keep_cols,
            drop_cols=drop_cols,
            random_seed=self.random_seed,
            model_type="T",
            control_learner_params=control_params,
            treatment_learner_params=treatment_params,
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
            "scoring_treatment_names": self.scoring_treatment_names,
            "random_seed": self.random_seed,
            "tuner_result": self.tuner_result,
        }
        joblib.dump(state, filepath)
        _logger.info("Saved TLearnerTuner state to %s", filepath)
        return filepath

    @classmethod
    def load(cls, filepath: str | Path) -> "TLearnerTuner":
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
        TLearnerTuner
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
            scoring_treatment_names=state.get("scoring_treatment_names"),
            random_seed=state.get("random_seed", DEFAULT_RANDOM_SEED),
        )
        tuner.tuner_result = state["tuner_result"]
        _logger.info("Loaded TLearnerTuner state from %s", filepath)
        return tuner
