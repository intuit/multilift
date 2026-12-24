import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator, clone

from multilift.constants import DEFAULT_RANDOM_SEED
from multilift.exceptions import ModelNotFittedError
from multilift.preproc import OneHotPreprocessor
from multilift.typing import NDArray, PandasDF, Series
from multilift.uplift._utils import _apply_threshold, _validate_learners
from multilift.uplift.eval import (
    UpliftExploreEvaluator,
    compute_best_uplift,
    compute_qini,
    plot_uplift_bins,
)
from multilift.uplift.meta import SLearnerClassifier, TLearnerClassifier

_logger = logging.getLogger(__name__)


class UpliftClassifierPipeline:
    """
    A complete pipeline for uplift modeling with classification-based learners.

    This class combines uplift model training, preprocessing, and evaluation
    into a single pipeline. It uses S-Learner or T-Learner with LightGBM
    classifier as the base learner and provides methods for policy
    recommendations and Qini curve evaluation.

    Parameters
    ----------
    control_name : str
        Name of the control group/treatment.
    *treatment_names : str
        Names of the treatment groups.
    keep_cols : list[str], optional
        Columns to keep during preprocessing.
    drop_cols : list[str], optional
        Columns to drop during preprocessing.
    random_seed : int, default=42
        Random seed for reproducibility.
    model_type : str, default="S"
        Type of meta-learner to use ("S" for S-Learner, "T" for T-Learner).
    preprocessor : OneHotPreprocessor, optional
        Pre-fitted preprocessor to use. If None, a new one will be created.
    lbm_verbosity : int, default=-1
        Verbosity level for LightGBM.
    learner : BaseEstimator, optional
        Scikit-learn classifier to use instead of LightGBM. It is cloned for every model,
        so the instance you pass is never fitted. ``random_seed`` and ``lbm_verbosity``
        do not apply to it. Custom classifiers must implement ``predict_proba``.
    control_learner : BaseEstimator, optional
        T-learner only. Classifier for the control model.
    treatment_learners : BaseEstimator or dict[str, BaseEstimator], optional
        T-learner only. One classifier for every treatment model, or a dict keyed by
        treatment name. Models without a learner of their own use ``learner``, or
        LightGBM if that is not given.
    **model_params : Any
        Additional parameters to pass to the LightGBM classifier.
        If model_type is "T", then control_learner_params and
        treatment_learner_params can also be passed.

    Examples
    --------
    >>> from multilift.datasets import make_uplift_data
    >>> data = make_uplift_data(4_000, random_state=0)
    >>> train, test = data.subset(range(2_000)), data.subset(range(2_000, 4_000))
    >>> pipeline = UpliftClassifierPipeline(
    ...     "control",
    ...     "discount", "free_shipping", "loyalty_points",
    ...     n_estimators=50,
    ...     learning_rate=0.1,
    ... ).fit(train.X, train.t, train.y)
    >>> pipeline.predict(test.X).shape
    (2000, 3)
    >>> qini_auc, qini_df = pipeline.evaluate(test.X, test.t, test.y)
    """

    def __init__(
        self,
        control_name: str,
        *treatment_names: str,
        keep_cols: list[str] | None = None,
        drop_cols: list[str] | None = None,
        random_seed: int = DEFAULT_RANDOM_SEED,
        model_type: str = "S",
        preprocessor: OneHotPreprocessor | None = None,
        lbm_verbosity: int = -1,
        learner: BaseEstimator | None = None,
        control_learner: BaseEstimator | None = None,
        treatment_learners: dict[str, BaseEstimator] | BaseEstimator | None = None,
        **model_params: Any,
    ):
        self._control_name = control_name
        self._treatment_names = list(treatment_names)

        # check if it is not a list of list
        if isinstance(self._treatment_names[0], list):
            raise TypeError(f"Treatment_names should not be nested lists: {self._treatment_names}")

        self._keep_cols = keep_cols
        self._drop_cols = drop_cols
        self._model_params = model_params or {}
        self._model_type = model_type
        self._random_seed = random_seed
        self._lbm_verbosity = lbm_verbosity

        self._preprocessor: OneHotPreprocessor | None = preprocessor
        self._model = None
        self._version = None

        seed = self._model_params.pop("random_state", None)
        if seed is not None:
            _logger.warning(
                "Random seed is set in model_params. Using random_seed=%s instead.", random_seed
            )

        _validate_learners(
            learner,
            control_learner,
            treatment_learners,
            treatment_names=self._treatment_names,
            model_type=model_type,
            model_params=self._model_params,
            classifier=True,
        )
        self._learner = learner
        self._control_learner = control_learner
        self._treatment_learners = treatment_learners

    def __repr__(self):
        """Return a string representation of the object."""
        return (
            f"UpliftClassifierPipeline("
            f"control_name={self._control_name}, "
            f"treatment_names={self._treatment_names}), "
            f"model_type={self._model_type})"
        )

    def _check_if_fitted(self):
        if self._model is None:
            raise ModelNotFittedError("Model is not fitted. Call fit() first.")

    @property
    def control_name(self) -> str:
        """Return the control name."""
        return self._control_name

    @property
    def treatment_names(self) -> list[str]:
        """Return the treatment names."""
        return self._treatment_names

    @property
    def preprocessor(self) -> OneHotPreprocessor | None:
        """Return the preprocessor."""
        return self._preprocessor

    @property
    def model(self) -> SLearnerClassifier | TLearnerClassifier | None:
        """Return the model."""
        return self._model

    @preprocessor.setter
    def preprocessor(self, preprocessor: OneHotPreprocessor) -> None:
        """Set the preprocessor."""
        self._preprocessor = preprocessor

    @model.setter
    def model(self, model: SLearnerClassifier | TLearnerClassifier) -> None:
        """Set the model."""
        self._model = model

    @property
    def version(self) -> str | None:
        """Return the version."""
        return self._version

    @version.setter
    def version(self, version: str) -> None:
        """Set the version."""
        self._version = version

    def get_feature_names(self, raw: bool = True) -> list[str]:
        """Return the feature names.

        Parameters
        ----------
        raw: Whether to return the non-transformed feature names

        Returns
        -------
        list[str]
            The feature names
        """
        if not self._preprocessor:
            raise RuntimeError("Preprocess is not initialized!")
        if raw:
            return self._preprocessor.get_raw_feature_names_out()
        return self._preprocessor.get_feature_names_out()

    def preprocess(self, X: PandasDF, training: bool = False) -> PandasDF:
        """
        Preprocess the input DataFrame.

        Parameters
        ----------
        X: The input DataFrame
        training: Whether the preprocessing is for training

        Returns
        -------
        PandasDF
            The preprocessed DataFrame

        Raises
        ------
        ModelNotFittedError
            If the preprocessor is not fitted and training is False
        """
        if self._preprocessor is None:
            if not training:
                raise ModelNotFittedError("Preprocessor is not fitted. Call fit() first.")

            self._preprocessor = OneHotPreprocessor(
                keep_cols=self._keep_cols, drop_cols=self._drop_cols
            )
        if training and not self._preprocessor.is_fitted:
            self._preprocessor.fit(X)
        x_encoded = self._preprocessor.transform(X)
        _logger.info("Preprocessed features shape: %s", x_encoded.shape)
        return x_encoded

    @staticmethod
    def _is_per_treatment_params(params: dict[str, Any]) -> bool:
        """Check if params is per-treatment (dict-of-dicts) vs shared (flat)."""
        return bool(params) and all(isinstance(v, dict) for v in params.values())

    def _init_custom_t_learner(self):
        learner = self._learner
        if learner is None:
            learner = LGBMClassifier(random_state=self._random_seed, verbose=self._lbm_verbosity)
        self._model = TLearnerClassifier(
            control_name=self._control_name,
            learner=learner,
            control_learner=self._control_learner,
            treatment_learners=self._treatment_learners,
        )

    def _init_t_learner(self):
        if any(
            custom is not None
            for custom in (self._learner, self._control_learner, self._treatment_learners)
        ):
            self._init_custom_t_learner()
            return

        control_learner_params = self._model_params.get("control_learner_params", {})
        treatment_learner_params = self._model_params.get("treatment_learner_params", {})

        if not control_learner_params and not treatment_learner_params:
            # No specific params — use shared model_params for all models
            learner = LGBMClassifier(
                random_state=self._random_seed, verbose=self._lbm_verbosity, **self._model_params
            )
            _logger.info(
                "Initializing T-Learner Classifier with shared params: %s", self._model_params
            )
            self._model = TLearnerClassifier(control_name=self._control_name, learner=learner)
            return

        control_learner = LGBMClassifier(
            random_state=self._random_seed, verbose=self._lbm_verbosity, **control_learner_params
        )

        if self._is_per_treatment_params(treatment_learner_params):
            # Per-treatment: {"T1": {params}, "T2": {params}}
            _logger.info("Initializing T-Learner Classifier with per-treatment params.")
            treatment_learners = {
                name: LGBMClassifier(
                    random_state=self._random_seed, verbose=self._lbm_verbosity, **params
                )
                for name, params in treatment_learner_params.items()
            }
            self._model = TLearnerClassifier(
                control_name=self._control_name,
                control_learner=control_learner,
                treatment_learners=treatment_learners,
            )
        else:
            # Shared treatment params: {params} applied to all treatments
            _logger.info("Initializing T-Learner Classifier with shared treatment params.")
            treatment_learner = LGBMClassifier(
                random_state=self._random_seed,
                verbose=self._lbm_verbosity,
                **treatment_learner_params,
            )
            self._model = TLearnerClassifier(
                control_name=self._control_name,
                control_learner=control_learner,
                treatment_learners=treatment_learner,
            )

    def fit(self, X: PandasDF, t: Series, y: Series) -> "UpliftClassifierPipeline":
        """
        Fit the model.

        Parameters
        ----------
        X: The input DataFrame
        t: The treatment Series
        y: The target Series (binary classification target: 0 or 1)

        Returns
        -------
        UpliftClassifierPipeline
            The fitted pipeline
        """
        x_encoded = self.preprocess(X, training=True)

        if self._model_type == "S":
            if self._learner is not None:
                learner = clone(self._learner)
            else:
                learner = LGBMClassifier(
                    random_state=self._random_seed,
                    verbose=self._lbm_verbosity,
                    **self._model_params,
                )
            _logger.info("Initializing S-Learner Classifier with params: %s", self._model_params)
            self._model = SLearnerClassifier(learner=learner, control_name=self._control_name)
        elif self._model_type == "T":
            self._init_t_learner()
        elif self._model_type == "X":
            raise NotImplementedError("X-Learner is not implemented yet.")
        else:
            raise ValueError(f"Invalid model type: {self._model_type}")

        self._model.fit(x_encoded, t, y)
        return self

    def predict(
        self,
        X: PandasDF,
        t: Series | None = None,
        y: Series | None = None,
        treatment_idx: int | None = None,
        treatment_indices: list[int] | None = None,
    ) -> PandasDF:
        """
        Predict the uplift for each treatment.

        Parameters
        ----------
        X : PandasDF
            The input DataFrame.
        t : Series, optional
            The treatment Series.
        y : Series, optional
            The target Series.
        treatment_idx : int, optional
            Single treatment index. Returns uplift for the specified treatment.
            Cannot be used with treatment_indices.
        treatment_indices : list[int], optional
            List of treatment indices. Returns uplift for the specified treatments.
            Cannot be used with treatment_idx.

        Returns
        -------
        PandasDF of shape (n, m)
            The predicted uplift for each treatment (or selected treatments).

        Raises
        ------
        ValueError
            If both treatment_idx and treatment_indices are provided.

        IndexError
            If any treatment index is out of bounds.
        """
        self._check_if_fitted()
        x_encoded = self.preprocess(X, training=False)
        tau = self._model.predict(x_encoded, treatment=t, y=y)

        if treatment_indices is None and treatment_idx is None:
            return pd.DataFrame(tau, columns=self._treatment_names, dtype=np.float32)

        if treatment_idx is not None and treatment_indices is not None:
            raise ValueError("Only one of treatment_idx or treatment_indices can be provided.")

        if treatment_idx is not None:
            treatment_indices = [treatment_idx]

        treatment_indices = np.array(treatment_indices)
        if any(treatment_indices < 0) or any(treatment_indices >= len(self._treatment_names)):
            raise IndexError(f"Invalid treatment indices: {treatment_indices}")

        treatment_names = np.array(self._treatment_names)[treatment_indices]
        _logger.info("Predicting uplift for treatments: %s", treatment_names)
        tau = tau[:, treatment_indices]
        return pd.DataFrame(tau, columns=treatment_names, dtype=np.float32)

    def policy(
        self,
        X: PandasDF,
        control_name: str | None = None,
        recipe_names: list[str] | None = None,
        threshold: float | dict[str, float] = 0.0,
    ) -> PandasDF:
        """
        Get optimal treatment policy for each individual.

        For each individual, selects the treatment with the highest positive uplift.
        If no treatment has positive uplift, recommends control.

        When *threshold* is a dict, each recipe has its own minimum cutoff.
        Treatments whose predicted uplift falls below their cutoff are masked
        out before the argmax selection.  Recipes absent from the dict default
        to a cutoff of 0.

        Parameters
        ----------
        X : PandasDF
            The input DataFrame with features.
        control_name : str, optional
            The name of the control group. If None, uses the name
            provided during initialization.
        recipe_names : list[str], optional
            The names of the treatments to recommend. If None, uses the names
            provided during initialization.
        threshold : float or dict[str, float], optional
            A single non-negative threshold (default 0.0) applied to the best
            uplift, **or** a mapping of ``{recipe_name: cutoff}`` for
            per-recipe cutoffs.

        Returns
        -------
        PandasDF
            A DataFrame with the predicted uplift for each treatment,
            the maximum uplift, and the recommended policy.

        Raises
        ------
        ModelNotFittedError
            If the model hasn't been fitted yet.

        ValueError
            - If recipe names do not match the number of treatments.
            - If any threshold value is negative.
            - If threshold dict contains unknown recipe names.
        """
        self._check_if_fitted()

        if (recipe_names is not None) and (len(recipe_names) != len(self._treatment_names)):
            raise ValueError(
                f"Recipe names must match the number of treatments: "
                f"{recipe_names} != {self._treatment_names}"
            )

        recipe_names = recipe_names or self._treatment_names
        control_name = control_name or self._control_name

        tau = self.predict(X).to_numpy(dtype=np.float32)
        max_uplifts = pd.Series(compute_best_uplift(tau), name="max_uplift")
        recipe_names_arr = np.array(recipe_names)

        _logger.info("Applying policy with threshold: %s", threshold)
        policies = _apply_threshold(tau, recipe_names_arr, control_name, threshold)

        tau = pd.DataFrame(tau, columns=recipe_names)
        return pd.concat([tau, max_uplifts, policies], axis=1)

    def policy_subset(
        self,
        X: PandasDF,
        treatment_indices: list[int],
        control_name: str | None = None,
        recipe_names: list[str] | None = None,
        threshold: float | dict[str, float] = 0.0,
    ) -> PandasDF:
        """
        Get optimal policy from a subset of treatments.

        For each individual, selects the treatment with the highest uplift
        among the specified subset. If the max uplift exceeds the threshold,
        recommends that treatment; otherwise recommends control.

        Parameters
        ----------
        X : PandasDF
            The input DataFrame with features.
        treatment_indices : list[int]
            List of treatment indices to consider (0-indexed).
        control_name : str, optional
            The name of the control group. If None, uses the name
            provided during initialization.
        recipe_names : list[str], optional
            The names of the treatments to recommend. Must match the length
            of treatment_indices. If None, uses the names corresponding to
            treatment_indices from initialization.
        threshold : float or dict[str, float], optional
            A single non-negative threshold (default 0.0) applied to the best
            uplift, **or** a mapping of ``{recipe_name: cutoff}`` for
            per-recipe cutoffs.

        Returns
        -------
        PandasDF
            A DataFrame with the predicted uplift for selected treatments,
            the maximum uplift, and the recommended policy.

        Raises
        ------
        ModelNotFittedError
            If the model hasn't been fitted yet.
        ValueError
            If treatment_indices is empty.
            If recipe_names length doesn't match treatment_indices.
            If any threshold value is negative.
            If any treatment index is out of bounds.
        """
        self._check_if_fitted()

        if not treatment_indices:
            raise ValueError("treatment_indices cannot be empty.")

        if recipe_names is not None and len(recipe_names) != len(treatment_indices):
            raise ValueError(
                f"recipe_names length ({len(recipe_names)}) must match "
                f"treatment_indices length ({len(treatment_indices)})"
            )

        control_name = control_name or self._control_name
        tau = self.predict(X, treatment_indices=treatment_indices).to_numpy(dtype=np.float32)

        if recipe_names is None:
            recipe_names = [self._treatment_names[i] for i in treatment_indices]

        _logger.info("Predicting policy for treatments: %s", recipe_names)
        max_uplifts = pd.Series(compute_best_uplift(tau), name="max_uplift")
        recipe_names_arr = np.array(recipe_names)

        policies = _apply_threshold(tau, recipe_names_arr, control_name, threshold)

        tau = pd.DataFrame(tau, columns=recipe_names)
        return pd.concat([tau, max_uplifts, policies], axis=1)

    def policy_single(
        self,
        X: PandasDF,
        treatment_idx: int,
        control_name: str | None = None,
        recipe_name: str | None = None,
        threshold: float = 0.0,
    ) -> PandasDF:
        """
        Get optimal policy between a single treatment and control.

        .. deprecated::
            Use :meth:`policy_subset` with a single-element list instead.

        Parameters
        ----------
        X : PandasDF
            The input DataFrame with features.
        treatment_idx : int
            The index of the treatment to evaluate (0-indexed).
        control_name : str, optional
            The name of the control group. If None, uses the name
            provided during initialization.
        recipe_name : str, optional
            The name of the treatment to recommend. If None, uses the name
            corresponding to treatment_idx from initialization.
        threshold : float, optional
            A non-negative threshold for the uplift, defaults to 0.0. If the uplift
            is less than or equal to this threshold, control is recommended.

        Returns
        -------
        PandasDF
            A DataFrame with the predicted uplift for the treatment,
            the maximum uplift, and the recommended policy.

        Raises
        ------
        ModelNotFittedError
            If the model hasn't been fitted yet.
        IndexError
            If treatment_idx is out of bounds.
        ValueError
            If threshold is negative.
        """
        warnings.warn(
            "policy_single is deprecated, use policy_subset with a single-element list instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        recipe_names = [recipe_name] if recipe_name is not None else None
        return self.policy_subset(
            X,
            treatment_indices=[treatment_idx],
            control_name=control_name,
            recipe_names=recipe_names,
            threshold=threshold,
        )

    def evaluate(self, X: PandasDF, t: Series, y: Series) -> tuple[float, PandasDF]:
        """
        Evaluate the model.

        Parameters
        ----------
        X: The input DataFrame
        t: The treatment Series
        y: The target Series

        Returns
        -------
        float
            The Qini AUC
        PandasDF
            The Qini DataFrame
        """
        self._check_if_fitted()
        tau = self.predict(X).to_numpy(dtype=np.float32)
        qini_auc, qini_df = compute_qini(tau, t, y, self._control_name, *self._treatment_names)
        _logger.info("Qini AUC: %s", qini_auc)
        return qini_auc, qini_df

    def plot(
        self,
        X: PandasDF,
        t: Series,
        y: Series,
        treatment_names: list[str] | None = None,
        name: str = "Binned Actual Uplift",
        **plot_kw,
    ) -> plt.Axes:
        """
        Plot the Qini curve.

        Parameters
        ----------
        X: The input DataFrame
        t: The treatment Series
        y: The target Series
        treatment_names: Optional subset of treatment names to plot
        name: The name of the plot
        plot_kw: Additional keyword arguments for plot_binned_actual_uplift

        Returns
        -------
        plt.Axes
            The axes of the plot
        """
        self._check_if_fitted()
        if not treatment_names:
            evaluator = UpliftExploreEvaluator(self._control_name, *self._treatment_names)
            tau = self.predict(X).to_numpy(dtype=np.float32)
            return evaluator.plot_binned_actual_uplift(t, y, tau, title=name, **plot_kw)

        if set(treatment_names) - set(self._treatment_names):
            raise ValueError("treatment_names must be a subset of treatment_names")

        evaluator = UpliftExploreEvaluator(self._control_name, *treatment_names)
        treatment_idxs = [self._treatment_names.index(name) for name in treatment_names]
        _logger.info(
            "Plotting for treatment names: %s, indices: %s", treatment_names, treatment_idxs
        )

        tau = self.predict(X, treatment_indices=treatment_idxs)
        allowed_recipes = [self._control_name, *treatment_names]
        mask = t.isin(allowed_recipes)

        return evaluator.plot_binned_actual_uplift(
            t[mask],
            y[mask],
            tau[mask].to_numpy(dtype=np.float32),
            title=name,
            **plot_kw,
        )

    def plot_uplift_bins(
        self,
        X: PandasDF,
        t: Series,
        y: Series,
        n_bins: int = 10,
        name: str = "Uplift Bins",
        **plot_kw,
    ):
        """
        Plot the uplift bins.

        Parameters
        ----------
        X: The input DataFrame
        t: The treatment Series
        y: The target Series
        n_bins: The number of bins
        name: The name of the plot
        plot_kw: Additional keyword arguments for plot_uplift_bins

        Returns
        -------
        plt.Axes
            The axes of the plot
        """
        self._check_if_fitted()
        tau = compute_best_uplift(self.predict(X))
        return plot_uplift_bins(
            t,
            y,
            tau,
            self._control_name,
            *self._treatment_names,
            n_bins=n_bins,
            name=name,
            **plot_kw,
        )

    def save(self, filepath: str | Path, version: str, compress: int | bool = 3) -> Path:
        """
        Save the fitted pipeline to disk.

        Parameters
        ----------
        filepath : str or Path
            Path where the pipeline will be saved. Will add .joblib extension if not present.
        version : str
            Version of the model.
        compress : int or bool, default=3
            Compression level (0-9). 0 or False means no compression,
            higher values mean more compression but slower save/load.

        Returns
        -------
        Path
            The path where the model was saved

        Raises
        ------
        ModelNotFittedError
            If the model hasn't been fitted yet.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from multilift.datasets import make_uplift_data
        >>> data = make_uplift_data(2_000, random_state=0)
        >>> pipeline = UpliftClassifierPipeline(
        ...     "control", *data.treatment_names, n_estimators=20
        ... ).fit(data.X, data.t, data.y)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     pipeline.save(Path(tmp) / "uplift_model", version="1.0.0").name  # adds .joblib
        ...     pipeline.save(Path(tmp) / "uplift_model.pkl", version="1.0.1", compress=False).name
        'uplift_model.joblib'
        'uplift_model.pkl'
        """
        self._check_if_fitted()
        filepath = Path(filepath)

        # Add extension if not present
        if not filepath.suffix:
            filepath = filepath.with_suffix(".joblib")

        # Create parent directory if it doesn't exist
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self._version = version

        # Prepare the state dictionary
        state = {
            # config
            "control_name": self._control_name,
            "treatment_names": self._treatment_names,
            "keep_cols": self._keep_cols,
            "drop_cols": self._drop_cols,
            "model_params": self._model_params,
            "learner": self._learner,
            "control_learner": self._control_learner,
            "treatment_learners": self._treatment_learners,
            "model_type": self._model_type,
            "random_seed": self._random_seed,
            # Fitted objects
            "preprocessor": self._preprocessor,
            "model": self._model,
            # Metadata
            "version": self._version,
            "class_name": self.__class__.__name__,
        }

        joblib.dump(state, filepath, compress=compress)
        _logger.info("Saved model to %s", filepath)
        return filepath

    def shap(self, X: PandasDF, **plot_kw) -> dict[str, NDArray]:
        """
        Compute and plot SHAP values for model interpretability.

        Parameters
        ----------
        X : PandasDF
            Input features to compute SHAP values for.

        Returns
        -------
        dict[str, NDArray]
            SHAP values for each treatment.

        Raises
        ------
        ModelNotFittedError
            If the model hasn't been fitted yet.
        """
        self._check_if_fitted()
        x_encoded = self.preprocess(X, training=False)
        feature_names = self.get_feature_names(raw=False)

        _logger.info("Computing SHAP for %s observations", x_encoded.shape[0])

        shap_dict = self._model.get_shap_values(X=x_encoded)
        self._model.plot_shap_values(
            X=x_encoded, features=feature_names, shap_dict=shap_dict, **plot_kw
        )
        return shap_dict

    @classmethod
    def load(cls, filepath: str | Path) -> "UpliftClassifierPipeline":
        """
        Load a fitted pipeline from disk.

        Parameters
        ----------
        filepath : str or Path
            Path to the saved pipeline file.

        Returns
        -------
        UpliftClassifierPipeline
            The loaded pipeline ready for prediction.

        Raises
        ------
        FileNotFoundError
            If the file doesn't exist.
        ValueError
            If the file format is incompatible.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> from multilift.datasets import make_uplift_data
        >>> data = make_uplift_data(2_000, random_state=0)
        >>> pipeline = UpliftClassifierPipeline(
        ...     "control", *data.treatment_names, n_estimators=20
        ... ).fit(data.X, data.t, data.y)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pipeline.save(Path(tmp) / "uplift_model", version="1.0.0")
        ...     loaded = UpliftClassifierPipeline.load(path)
        >>> loaded.version
        '1.0.0'
        >>> loaded.predict(data.X).shape
        (2000, 3)
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        # Load the state dictionary
        try:
            state = joblib.load(filepath)
        except Exception as e:
            raise ValueError(f"Failed to load model from {filepath}: {e}")

        # Reconstruct the pipeline
        treatment_names = state["treatment_names"]
        if isinstance(treatment_names[0], list):
            treatment_names = [t[0] for t in treatment_names]

        uplift_pl = cls(
            state["control_name"],
            *treatment_names,
            keep_cols=state.get("keep_cols"),
            drop_cols=state.get("drop_cols"),
            random_seed=state.get("random_seed", DEFAULT_RANDOM_SEED),
            model_type=state.get("model_type", "S"),
            learner=state.get("learner"),
            control_learner=state.get("control_learner"),
            treatment_learners=state.get("treatment_learners"),
            **state.get("model_params", {}),
        )
        uplift_pl.preprocessor = state["preprocessor"]
        uplift_pl.model = state["model"]
        uplift_pl.version = state.get("version")

        _logger.info("Loaded model from %s", filepath)
        return uplift_pl
