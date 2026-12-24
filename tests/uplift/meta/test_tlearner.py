"""Tests for TLearnerRegressor."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from multilift.exceptions import ModelNotFittedError
from multilift.uplift.meta import TLearnerRegressor

DEFAULT_RANDOM_SEED = 42
N_ESTIMATORS_SMALL = 10
N_TREATMENTS_TWO = 2
N_TREATMENTS_FOUR = 4
MAX_DEPTH_SHALLOW = 3
MAX_DEPTH_DEEP = 8
MAX_DEPTH_RESOLVE = 7


@pytest.fixture(scope="module")
def sample_data():
    """Create sample numpy data with 2 treatments + 1 control."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    n = 150

    X = rng.normal(0, 1, (n, 3))
    treatment = rng.choice(["control", "T1", "T2"], n)

    # Outcome with different treatment effects
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.1, n)
    y[treatment == "T1"] += 0.3
    y[treatment == "T2"] += 0.5

    return X, treatment, y


@pytest.fixture(scope="module")
def sample_data_four_treatments():
    """Create sample numpy data with 4 treatments + 1 control."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    n = 250

    X = rng.normal(0, 1, (n, 3))
    treatment = rng.choice(["control", "T1", "T2", "T3", "T4"], n)

    y = X[:, 0] + rng.normal(0, 0.1, n)
    y[treatment == "T1"] += 0.2
    y[treatment == "T2"] += 0.3
    y[treatment == "T3"] += 0.4
    y[treatment == "T4"] += 0.5

    return X, treatment, y


def _make_lgbm(seed=DEFAULT_RANDOM_SEED, **kwargs):
    """Create a small LGBMRegressor for testing."""
    return LGBMRegressor(random_state=seed, n_estimators=N_ESTIMATORS_SMALL, verbosity=-1, **kwargs)


class TestInit:
    """Tests for TLearnerRegressor construction."""

    def test_init_with_shared_learner(self):
        """Test init with a single shared learner template."""
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        assert model.control_name == "control"
        assert not model.is_fitted

    def test_init_with_control_and_treatment_learners(self):
        """Test init with separate control and treatment learners."""
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners=_make_lgbm(max_depth=4),
        )
        assert model.control_name == "control"

    def test_init_with_per_treatment_dict(self):
        """Test init with a per-treatment learner dict."""
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners={
                "T1": _make_lgbm(max_depth=3),
                "T2": _make_lgbm(max_depth=5),
            },
        )
        assert model.control_name == "control"

    def test_init_no_learner_raises(self):
        """Test that providing no learner raises ValueError."""
        with pytest.raises(ValueError, match="Provide either"):
            TLearnerRegressor(control_name="control")

    def test_init_only_control_learner_raises(self):
        """Test that providing only control_learner raises ValueError."""
        with pytest.raises(ValueError, match="Provide either"):
            TLearnerRegressor(control_name="control", control_learner=_make_lgbm())

    def test_init_only_treatment_learners_raises(self):
        """Test that providing only treatment_learners raises ValueError."""
        with pytest.raises(ValueError, match="Provide either"):
            TLearnerRegressor(control_name="control", treatment_learners=_make_lgbm())


class TestProperties:
    """Tests for TLearnerRegressor properties."""

    def test_t_groups_before_fit_raises(self):
        """Test that accessing t_groups before fit raises error."""
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        with pytest.raises(ModelNotFittedError):
            _ = model.t_groups

    def test_is_fitted_false_before_fit(self):
        """Test is_fitted is False before fitting."""
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        assert not model.is_fitted

    def test_is_fitted_true_after_fit(self, sample_data):
        """Test is_fitted is True after fitting."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)
        assert model.is_fitted

    def test_t_groups_sorted(self, sample_data):
        """Test that t_groups returns sorted treatment names."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)
        assert list(model.t_groups) == ["T1", "T2"]


class TestFit:
    """Tests for TLearnerRegressor.fit."""

    def test_fit_shared_learner(self, sample_data):
        """Test fit with a shared learner template."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        result = model.fit(X, treatment, y)

        assert result is model
        assert model.model_c is not None
        assert len(model.models_t) == N_TREATMENTS_TWO
        assert set(model.models_t.keys()) == {"T1", "T2"}

    def test_fit_separate_control_and_treatment(self, sample_data):
        """Test fit with separate control and treatment learners."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(max_depth=3),
            treatment_learners=_make_lgbm(max_depth=6),
        )
        model.fit(X, treatment, y)

        assert model.is_fitted
        assert len(model.models_t) == N_TREATMENTS_TWO

    def test_fit_per_treatment_dict(self, sample_data):
        """Test fit with per-treatment learner dict."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners={
                "T1": _make_lgbm(max_depth=3),
                "T2": _make_lgbm(max_depth=6),
            },
        )
        model.fit(X, treatment, y)

        assert model.is_fitted
        assert len(model.models_t) == N_TREATMENTS_TWO

    def test_fit_four_treatments(self, sample_data_four_treatments):
        """Test fit with 4 treatments yields 5 total models."""
        X, treatment, y = sample_data_four_treatments
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        # 1 control + 4 treatment = 5 models
        assert model.model_c is not None
        assert len(model.models_t) == N_TREATMENTS_FOUR
        assert list(model.t_groups) == ["T1", "T2", "T3", "T4"]

    def test_fit_single_control_model(self, sample_data):
        """Verify only one control model is trained (not one per treatment)."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        # model_c is a single estimator, not a dict
        assert not isinstance(model.model_c, dict)
        assert hasattr(model.model_c, "predict")

    def test_fit_missing_treatment_in_dict_with_fallback(self, sample_data):
        """When dict is missing a key but learner is set, falls back."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(
            control_name="control",
            learner=_make_lgbm(),
            control_learner=_make_lgbm(),
            treatment_learners={
                "T1": _make_lgbm(max_depth=3),
                # T2 missing — should fall back to learner
            },
        )
        model.fit(X, treatment, y)

        assert model.is_fitted
        assert "T2" in model.models_t

    def test_fit_missing_treatment_in_dict_no_fallback_raises(self):
        """When dict is missing a key and no fallback learner, raises."""
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners={
                "T1": _make_lgbm(),
                # T2 missing and no fallback learner
            },
        )

        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        X = rng.normal(0, 1, (60, 2))
        treatment = rng.choice(["control", "T1", "T2"], 60)
        y = rng.normal(0, 1, 60)

        with pytest.raises(ValueError, match="No learner found for treatment group"):
            model.fit(X, treatment, y)


class TestPredict:
    """Tests for TLearnerRegressor.predict."""

    def test_predict_not_fitted_raises(self):
        """Test predict raises error when model is not fitted."""
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        X = np.random.default_rng(0).normal(0, 1, (10, 3))
        with pytest.raises(ModelNotFittedError):
            model.predict(X)

    def test_predict_shape(self, sample_data):
        """Test predict returns correct shape."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        te = model.predict(X)

        assert te.shape == (X.shape[0], N_TREATMENTS_TWO)
        assert np.isfinite(te).all()

    def test_predict_four_treatments(self, sample_data_four_treatments):
        """Test predict with 4 treatment groups."""
        X, treatment, y = sample_data_four_treatments
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        te = model.predict(X)

        assert te.shape == (X.shape[0], N_TREATMENTS_FOUR)
        assert np.isfinite(te).all()

    def test_predict_per_treatment_params_produces_valid_output(self, sample_data):
        """Per-treatment learners with independent params produce valid predictions."""
        X, treatment, y = sample_data

        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners={
                "T1": _make_lgbm(max_depth=MAX_DEPTH_SHALLOW),
                "T2": _make_lgbm(max_depth=MAX_DEPTH_DEEP),
            },
        )
        model.fit(X, treatment, y)
        te = model.predict(X)

        assert te.shape == (X.shape[0], N_TREATMENTS_TWO)
        assert np.isfinite(te).all()

        # Verify the treatment models actually have different hyperparams
        assert model.models_t["T1"].max_depth == MAX_DEPTH_SHALLOW
        assert model.models_t["T2"].max_depth == MAX_DEPTH_DEEP


class TestShap:
    """Tests for SHAP value computation."""

    def test_get_shap_values_not_fitted_raises(self):
        """Test get_shap_values raises error when model is not fitted."""
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        X = np.random.default_rng(0).normal(0, 1, (10, 3))
        with pytest.raises(ModelNotFittedError):
            model.get_shap_values(X)

    def test_get_shap_values_returns_dict(self, sample_data):
        """Test get_shap_values returns a dict keyed by treatment group."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        shap_dict = model.get_shap_values(X)

        assert isinstance(shap_dict, dict)
        assert set(shap_dict.keys()) == {"T1", "T2"}

    def test_get_shap_values_shape(self, sample_data):
        """Test that each SHAP array has shape (n_samples, n_features)."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        shap_dict = model.get_shap_values(X)

        for group in model.t_groups:
            assert shap_dict[group].shape == X.shape

    def test_get_shap_values_four_treatments(self, sample_data_four_treatments):
        """Test SHAP values with 4 treatment groups."""
        X, treatment, y = sample_data_four_treatments
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        shap_dict = model.get_shap_values(X)

        assert len(shap_dict) == N_TREATMENTS_FOUR
        for group in model.t_groups:
            assert shap_dict[group].shape == X.shape

    def test_plot_shap_values_runs(self, sample_data):
        """Test that plot_shap_values executes without error."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        # Should not raise
        model.plot_shap_values(X, features=["f1", "f2", "f3"])
        plt.close("all")

    def test_plot_shap_values_with_precomputed(self, sample_data):
        """Test plot_shap_values with pre-computed shap_dict."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        shap_dict = model.get_shap_values(X)
        # Should reuse pre-computed values, not recompute
        model.plot_shap_values(X, shap_dict=shap_dict)
        plt.close("all")


class TestLearnerResolution:
    """Tests for the internal learner resolution logic."""

    def test_resolve_control_uses_control_learner_over_default(self):
        """Test control_learner takes priority over learner."""
        default = LinearRegression()
        control = _make_lgbm()
        model = TLearnerRegressor(control_name="control", learner=default, control_learner=control)
        resolved = model._resolve_control_learner()
        assert isinstance(resolved, LGBMRegressor)

    def test_resolve_control_falls_back_to_learner(self):
        """Test control falls back to shared learner when no override."""
        default = _make_lgbm()
        model = TLearnerRegressor(control_name="control", learner=default)
        resolved = model._resolve_control_learner()
        assert isinstance(resolved, LGBMRegressor)

    def test_resolve_treatment_uses_dict_entry(self):
        """Test treatment resolution picks the matching dict entry."""
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners={
                "T1": LinearRegression(),
                "T2": _make_lgbm(),
            },
        )
        resolved = model._resolve_treatment_learner("T1")
        assert isinstance(resolved, LinearRegression)

    def test_resolve_treatment_single_estimator(self):
        """Test treatment resolution clones a single estimator template."""
        template = _make_lgbm(max_depth=MAX_DEPTH_RESOLVE)
        model = TLearnerRegressor(
            control_name="control",
            control_learner=_make_lgbm(),
            treatment_learners=template,
        )
        resolved = model._resolve_treatment_learner("T1")
        assert isinstance(resolved, LGBMRegressor)
        assert resolved.max_depth == MAX_DEPTH_RESOLVE

    def test_resolve_returns_clone_not_same_instance(self):
        """Test that resolved learners are clones, not the same object."""
        template = _make_lgbm()
        model = TLearnerRegressor(control_name="control", learner=template)

        r1 = model._resolve_treatment_learner("T1")
        r2 = model._resolve_treatment_learner("T2")
        assert r1 is not r2
        assert r1 is not template


class TestFitSampleWeight:
    """Tests for sample_weight support in TLearnerRegressor.fit."""

    def test_fit_with_sample_weight_matches_replicated_rows(self, sample_data):
        """Weighted fit matches fitting on rows repeated by integer weights."""
        X, treatment, y = sample_data
        weights = np.random.default_rng(0).integers(1, 4, size=X.shape[0])

        weighted = TLearnerRegressor(control_name="control", learner=LinearRegression())
        weighted.fit(X, treatment, y, sample_weight=weights)

        repeated = TLearnerRegressor(control_name="control", learner=LinearRegression())
        repeated.fit(
            np.repeat(X, weights, axis=0),
            np.repeat(treatment, weights),
            np.repeat(y, weights),
        )

        assert np.allclose(weighted.predict(X), repeated.predict(X))

    def test_fit_with_pandas_sample_weight(self, sample_data):
        """sample_weight accepts a pandas Series."""
        X, treatment, y = sample_data
        weights = pd.Series(np.ones(X.shape[0]))
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y, sample_weight=weights)
        assert model.is_fitted

    @pytest.mark.parametrize(
        ("sample_weight", "match"),
        [
            (np.ones(10), "length"),
            (np.full(150, -1.0), "non-negative"),
            (np.ones((150, 1)), "1-D"),
        ],
    )
    def test_fit_invalid_sample_weight_raises(self, sample_data, sample_weight, match):
        """Invalid sample_weight raises ValueError."""
        X, treatment, y = sample_data
        model = TLearnerRegressor(control_name="control", learner=_make_lgbm())
        with pytest.raises(ValueError, match=match):
            model.fit(X, treatment, y, sample_weight=sample_weight)
