"""Tests for SLearnerRegressor."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from multilift.exceptions import ModelNotFittedError
from multilift.uplift.meta import SLearnerRegressor

DEFAULT_RANDOM_SEED = 42
N_ESTIMATORS_SMALL = 10
N_TREATMENTS_TWO = 2
N_TREATMENTS_FOUR = 4


@pytest.fixture(scope="module")
def sample_data():
    """Create sample numpy data with 2 treatments + 1 control."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    n = 150

    X = rng.normal(0, 1, (n, 3))
    treatment = rng.choice(["control", "T1", "T2"], n)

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


@pytest.fixture(scope="module")
def fitted_model(sample_data):
    """Return a fitted SLearnerRegressor on 2-treatment data."""
    X, treatment, y = sample_data
    model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
    model.fit(X, treatment, y)
    return model, X


class TestInit:
    """Tests for SLearnerRegressor construction."""

    def test_init_stores_control_name(self):
        """Test that control_name is stored correctly."""
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        assert model.control_name == "control"
        assert not model.is_fitted

    def test_is_fitted_false_before_fit(self):
        """Test is_fitted is False before fitting."""
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        assert not model.is_fitted


class TestFit:
    """Tests for SLearnerRegressor.fit."""

    def test_fit_returns_self(self, sample_data):
        """Test fit returns self for method chaining."""
        X, treatment, y = sample_data
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        result = model.fit(X, treatment, y)
        assert result is model

    def test_fit_two_treatments(self, sample_data):
        """Test fit with 2 treatments creates 2 models."""
        X, treatment, y = sample_data
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        assert model.is_fitted
        assert len(model.models) == N_TREATMENTS_TWO
        assert set(model.models.keys()) == {"T1", "T2"}
        assert list(model.t_groups) == ["T1", "T2"]

    def test_fit_four_treatments(self, sample_data_four_treatments):
        """Test fit with 4 treatments creates 4 models."""
        X, treatment, y = sample_data_four_treatments
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        assert len(model.models) == N_TREATMENTS_FOUR
        assert list(model.t_groups) == ["T1", "T2", "T3", "T4"]

    def test_fit_models_are_independent_copies(self, sample_data):
        """Test that each treatment model is a distinct object."""
        X, treatment, y = sample_data
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        assert model.models["T1"] is not model.models["T2"]

    def test_fit_uses_treatment_indicator(self, sample_data):
        """Each model is trained on n_features + 1 (treatment indicator)."""
        X, treatment, y = sample_data
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        for group in model.t_groups:
            assert model.models[group].n_features_in_ == X.shape[1] + 1


class TestPredict:
    """Tests for SLearnerRegressor.predict."""

    def test_predict_not_fitted_raises(self):
        """Test predict raises error when model is not fitted."""
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        X = np.random.default_rng(0).normal(0, 1, (10, 3))
        with pytest.raises(ModelNotFittedError):
            model.predict(X)

    def test_predict_shape(self, fitted_model):
        """Test predict returns correct shape."""
        model, X = fitted_model
        te = model.predict(X)
        assert te.shape == (X.shape[0], N_TREATMENTS_TWO)
        assert np.isfinite(te).all()

    def test_predict_four_treatments(self, sample_data_four_treatments):
        """Test predict with 4 treatment groups."""
        X, treatment, y = sample_data_four_treatments
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        te = model.predict(X)
        assert te.shape == (X.shape[0], N_TREATMENTS_FOUR)
        assert np.isfinite(te).all()

    def test_predict_ignores_extra_kwargs(self, fitted_model):
        """Extra kwargs (treatment, y) are silently ignored."""
        model, X = fitted_model
        te = model.predict(X, treatment=None, y=None)
        assert te.shape == (X.shape[0], N_TREATMENTS_TWO)


class TestShap:
    """Tests for SHAP value computation."""

    def test_get_shap_values_not_fitted_raises(self):
        """Test get_shap_values raises error when model is not fitted."""
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        X = np.random.default_rng(0).normal(0, 1, (10, 3))
        with pytest.raises(ModelNotFittedError):
            model.get_shap_values(X)

    def test_get_shap_values_returns_dict(self, fitted_model):
        """Test get_shap_values returns a dict keyed by treatment group."""
        model, X = fitted_model
        shap_dict = model.get_shap_values(X)
        assert isinstance(shap_dict, dict)
        assert set(shap_dict.keys()) == {"T1", "T2"}

    def test_get_shap_values_shape(self, fitted_model):
        """SHAP arrays should be (n_samples, n_features) — no treatment indicator column."""
        model, X = fitted_model
        shap_dict = model.get_shap_values(X)
        for group in model.t_groups:
            assert shap_dict[group].shape == X.shape

    def test_get_shap_values_four_treatments(self, sample_data_four_treatments):
        """Test SHAP values with 4 treatment groups."""
        X, treatment, y = sample_data_four_treatments
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        model.fit(X, treatment, y)

        shap_dict = model.get_shap_values(X)
        assert len(shap_dict) == N_TREATMENTS_FOUR
        for group in model.t_groups:
            assert shap_dict[group].shape == X.shape

    def test_plot_shap_values_runs(self, fitted_model):
        """Test that plot_shap_values executes without error."""
        model, X = fitted_model
        model.plot_shap_values(X, features=["f1", "f2", "f3"], show=False)
        plt.close("all")

    def test_plot_shap_values_with_precomputed(self, fitted_model):
        """Test plot_shap_values with pre-computed shap_dict."""
        model, X = fitted_model
        shap_dict = model.get_shap_values(X)
        model.plot_shap_values(X, shap_dict=shap_dict, show=False)
        plt.close("all")

    def test_plot_shap_values_save(self, fitted_model, tmp_path):
        """Test that save_dir creates plot files on disk."""
        model, X = fitted_model
        save_dir = tmp_path / "shap_plots"
        model.plot_shap_values(X, features=["f1", "f2", "f3"], show=False, save_dir=save_dir)
        plt.close("all")

        assert save_dir.exists()
        assert (save_dir / "shap_T1.png").exists()
        assert (save_dir / "shap_T2.png").exists()


class TestFitSampleWeight:
    """Tests for sample_weight support in SLearnerRegressor.fit."""

    def test_fit_with_sample_weight_matches_replicated_rows(self, sample_data):
        """Weighted fit matches fitting on rows repeated by integer weights."""
        X, treatment, y = sample_data
        weights = np.random.default_rng(0).integers(1, 4, size=X.shape[0])

        weighted = SLearnerRegressor(control_name="control", learner=LinearRegression())
        weighted.fit(X, treatment, y, sample_weight=weights)

        repeated = SLearnerRegressor(control_name="control", learner=LinearRegression())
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
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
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
        model = SLearnerRegressor(control_name="control", learner=_make_lgbm())
        with pytest.raises(ValueError, match=match):
            model.fit(X, treatment, y, sample_weight=sample_weight)
