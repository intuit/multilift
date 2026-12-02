"""Tests for the uplift tuner classes."""

import numpy as np
import pandas as pd
import pytest

from multilift.constants import DEFAULT_PARAM_GRID, DEFAULT_TOP_N_MODELS
from multilift.exceptions import ModelNotFittedError
from multilift.uplift.tuner import (
    SLearnerTuner,
    TLearnerTuner,
    TunerResult,
    qini_scorer,
    top_decile_scorer,
)

# Test constants
DEFAULT_RANDOM_SEED = 42
N_SAMPLES = 200
N_TREATMENTS = 2
EXPECTED_RESULTS_COUNT_2 = 2
EXPECTED_RESULTS_COUNT_3 = 3
EXPECTED_RESULTS_COUNT_5 = 5
EXPECTED_SCORE_HIGH = 0.5
EXPECTED_SCORE_MID = 0.4


@pytest.fixture(scope="module")
def sample_data():
    """Create sample data for testing with train/val split."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)

    # Create synthetic data with clear treatment effect
    n_train = N_SAMPLES
    n_val = N_SAMPLES // 2

    def make_data(n):
        X = pd.DataFrame(
            {
                "feature1": rng.normal(0, 1, n),
                "feature2": rng.normal(0, 1, n),
                "feature3": rng.choice(["A", "B", "C"], n),
            }
        )
        t = pd.Series(rng.choice(["control", "treatment_A", "treatment_B"], n))

        # Outcome with treatment effect
        base = X["feature1"] + 0.5 * X["feature2"] + rng.normal(0, 0.1, n)
        effect_a = np.where(t == "treatment_A", 0.3 * X["feature1"], 0)
        effect_b = np.where(t == "treatment_B", 0.2, 0)
        y = pd.Series(base + effect_a + effect_b)

        return X, t, y

    X_train, t_train, y_train = make_data(n_train)
    X_val, t_val, y_val = make_data(n_val)

    return {
        "X_train": X_train,
        "t_train": t_train,
        "y_train": y_train,
        "X_val": X_val,
        "t_val": t_val,
        "y_val": y_val,
    }


class TestTunerResult:
    """Tests for TunerResult dataclass."""

    def test_to_dataframe_empty(self):
        """Test to_dataframe with empty results."""
        result = TunerResult(best_params={}, best_score=0.0, all_results=[])
        df = result.to_dataframe()
        assert df.empty

    def test_to_dataframe_with_t_learner_results(self):
        """Test to_dataframe with T-Learner results."""
        result = TunerResult(
            best_params={"control_learner_params": {"n_estimators": 100}},
            best_score=0.5,
            all_results=[
                {
                    "control_params": {"n_estimators": 100},
                    "treatment_params": {"n_estimators": 100},
                    "score": 0.5,
                },
                {
                    "control_params": {"n_estimators": 200},
                    "treatment_params": {"n_estimators": 200},
                    "score": 0.4,
                },
            ],
        )
        df = result.to_dataframe()

        assert len(df) == EXPECTED_RESULTS_COUNT_2
        assert "score" in df.columns
        assert "control_n_estimators" in df.columns
        assert "treatment_n_estimators" in df.columns
        # Check sorted by score descending
        assert df.iloc[0]["score"] == EXPECTED_SCORE_HIGH

    def test_to_dataframe_with_s_learner_results(self):
        """Test to_dataframe with S-Learner results."""
        result = TunerResult(
            best_params={"n_estimators": 100},
            best_score=0.5,
            all_results=[
                {"params": {"n_estimators": 100, "max_depth": 3}, "score": 0.5},
                {"params": {"n_estimators": 200, "max_depth": 4}, "score": 0.4},
            ],
        )
        df = result.to_dataframe()

        assert len(df) == EXPECTED_RESULTS_COUNT_2
        assert "score" in df.columns
        assert "n_estimators" in df.columns
        assert "max_depth" in df.columns
        # Check sorted by score descending
        assert df.iloc[0]["score"] == EXPECTED_SCORE_HIGH

    def test_top_n(self):
        """Test top_n property."""
        result = TunerResult(
            best_params={},
            best_score=0.5,
            all_results=[
                {"score": 0.3},
                {"score": 0.5},
                {"score": 0.4},
            ],
        )
        top = result.top_n(EXPECTED_RESULTS_COUNT_2)
        assert len(top) == EXPECTED_RESULTS_COUNT_2
        assert top[0]["score"] == EXPECTED_SCORE_HIGH
        assert top[1]["score"] == EXPECTED_SCORE_MID


class TestTLearnerTuner:
    """Tests for TLearnerTuner class."""

    def test_init_default_scorer(self):
        """Test initialization with default top_decile scorer."""
        tuner = TLearnerTuner("control", ["treatment_A", "treatment_B"])

        assert tuner.control_name == "control"
        assert tuner.treatment_names == ["treatment_A", "treatment_B"]
        assert tuner._scorer == top_decile_scorer

    def test_init_qini_scorer(self):
        """Test initialization with qini scorer."""
        tuner = TLearnerTuner("control", ["treatment_A", "treatment_B"], scoring="qini")

        assert tuner._scorer == qini_scorer

    def test_init_custom_scorer(self):
        """Test initialization with custom scorer."""

        def custom_scorer(tau, t, y, control, treatments):
            return float(np.mean(tau))

        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            scoring=custom_scorer,
        )
        assert tuner._scorer == custom_scorer

    def test_init_invalid_scorer(self):
        """Test initialization with invalid scorer raises error."""
        with pytest.raises(ValueError, match="Unknown scoring metric"):
            TLearnerTuner("control", ["treatment_A"], scoring="invalid")

    def test_default_param_grid(self):
        """Test default parameter grid from constants."""
        assert "n_estimators" in DEFAULT_PARAM_GRID
        assert "max_depth" in DEFAULT_PARAM_GRID
        assert "learning_rate" in DEFAULT_PARAM_GRID
        assert isinstance(DEFAULT_PARAM_GRID["n_estimators"], list)

    def test_tune_shared_params(self, sample_data):
        """Test tuning with shared parameter grid samples independently for control/treatment."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        # Larger grid to ensure different samples
        param_grid = {
            "n_estimators": [10, 15, 20, 25],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.05, 0.1, 0.15],
        }

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=5,
            verbose=False,
        )

        assert isinstance(result, TunerResult)
        assert result.best_score > -np.inf
        assert "control_learner_params" in result.best_params
        assert "treatment_learner_params" in result.best_params
        assert len(result.all_results) == EXPECTED_RESULTS_COUNT_5

        # Verify control and treatment are sampled independently (can have different params)
        # With a larger grid and more iterations, we expect at least some to differ
        has_different_params = any(
            r["control_params"] != r["treatment_params"] for r in result.all_results
        )
        assert has_different_params, "Control and treatment should be sampled independently"

    def test_tune_separate_params(self, sample_data):
        """Test tuning with separate control and treatment parameter grids."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        # Each grid has 2 possible combinations
        control_grid = {"n_estimators": [10, 15], "max_depth": [3], "learning_rate": [0.1]}
        treatment_grid = {"n_estimators": [20, 25], "max_depth": [4], "learning_rate": [0.05]}

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            control_param_grid=control_grid,
            treatment_param_grid=treatment_grid,
            n_iter=2,
            verbose=False,
        )

        assert isinstance(result, TunerResult)
        assert len(result.all_results) == EXPECTED_RESULTS_COUNT_2
        # Verify different params were used
        ctrl_params = [r["control_params"] for r in result.all_results]
        treat_params = [r["treatment_params"] for r in result.all_results]
        assert all("n_estimators" in p for p in ctrl_params)
        assert all("n_estimators" in p for p in treat_params)

    def test_tune_with_custom_scorer(self, sample_data):
        """Test tuning with a custom scoring function."""

        # Custom scorer: maximize mean predicted uplift
        def mean_uplift_scorer(tau, t, y, control_name, treatment_names):
            return float(np.mean(tau))

        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            scoring=mean_uplift_scorer,
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 20],
            "max_depth": [3, 4],
            "learning_rate": [0.1],
        }

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=3,
            verbose=False,
        )

        # Verify tuning completed successfully
        assert isinstance(result, TunerResult)
        assert result.best_score > -np.inf
        assert len(result.all_results) == EXPECTED_RESULTS_COUNT_3

        # Verify the scorer was actually used (scores should be mean uplift values)
        for r in result.all_results:
            # Mean uplift is typically a small number, not Qini AUC scale
            assert isinstance(r["score"], float)

    def test_tune_with_custom_scorer_maximizing_positive_rate(self, sample_data):
        """Test custom scorer that maximizes fraction of positive uplifts."""

        def positive_uplift_rate_scorer(tau, t, y, control_name, treatment_names):
            # Score: fraction of samples with positive predicted uplift
            best_uplift = np.max(tau, axis=1)
            return float(np.mean(best_uplift > 0))

        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            scoring=positive_uplift_rate_scorer,
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {"n_estimators": [10], "max_depth": [3, 5], "learning_rate": [0.1]}

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=2,
            verbose=False,
        )

        # Scores should be between 0 and 1 (fraction)
        for r in result.all_results:
            assert 0 <= r["score"] <= 1

    def test_fit_best(self, sample_data):
        """Test fitting with best parameters."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}

        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        # fit_best uses tuner.tuner_result internally
        pipeline = tuner.fit_best(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )

        # Should be able to predict
        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS

    def test_fit_model_at_index(self, sample_data):
        """Test fitting model at a specific index."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 15],
            "max_depth": [3, 4],
            "learning_rate": [0.1],
        }

        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=5,
            verbose=False,
        )

        # Fit model at index 0 (best model)
        pipeline = tuner.fit_model_at_index(
            0,
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )

        # Should be able to predict
        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS

    def test_fit_model_at_index_invalid_index_negative(self, sample_data):
        """Test fit_model_at_index raises error for negative index."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        tuner.tuner_result = TunerResult(best_params={}, best_score=0.0, all_results=[])

        with pytest.raises(ValueError, match="Index out of range"):
            tuner.fit_model_at_index(
                -1,
                sample_data["X_train"],
                sample_data["t_train"],
                sample_data["y_train"],
            )

    def test_fit_model_at_index_invalid_index_too_large(self, sample_data):
        """Test fit_model_at_index raises error for index >= DEFAULT_TOP_N_MODELS."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        tuner.tuner_result = TunerResult(best_params={}, best_score=0.0, all_results=[])

        with pytest.raises(ValueError, match="Index out of range"):
            tuner.fit_model_at_index(
                DEFAULT_TOP_N_MODELS,
                sample_data["X_train"],
                sample_data["t_train"],
                sample_data["y_train"],
            )

    def test_fit_model_at_index_not_tuned(self, sample_data):
        """Test fit_model_at_index raises error when tuner has not been run."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        with pytest.raises(ModelNotFittedError, match="Tuner result is not set"):
            tuner.fit_model_at_index(
                0,
                sample_data["X_train"],
                sample_data["t_train"],
                sample_data["y_train"],
            )

    def test_tune_independent_treatments(self, sample_data):
        """Test tuning with independent per-treatment hyperparameters."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 15, 20, 25],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.05, 0.1, 0.15],
        }

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=5,
            independent_treatments=True,
            verbose=False,
        )

        assert isinstance(result, TunerResult)
        assert result.best_score > -np.inf
        assert len(result.all_results) == EXPECTED_RESULTS_COUNT_5

        # treatment_params should be a dict-of-dicts keyed by treatment name
        for r in result.all_results:
            tp = r["treatment_params"]
            assert isinstance(tp, dict)
            assert "treatment_A" in tp
            assert "treatment_B" in tp
            assert isinstance(tp["treatment_A"], dict)
            assert isinstance(tp["treatment_B"], dict)

        # best_params should propagate the dict-of-dicts format
        best_tp = result.best_params["treatment_learner_params"]
        assert "treatment_A" in best_tp
        assert "treatment_B" in best_tp

    def test_tune_independent_treatments_params_can_differ(self, sample_data):
        """Test that independent mode produces different params across treatments."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 15, 20, 25],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.05, 0.1, 0.15],
        }

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=5,
            independent_treatments=True,
            verbose=False,
        )

        has_different = any(
            r["treatment_params"]["treatment_A"] != r["treatment_params"]["treatment_B"]
            for r in result.all_results
        )
        assert has_different, "Independent treatments should allow different params per group"

    def test_fit_best_independent_treatments(self, sample_data):
        """Test fit_best works correctly after independent tuning."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}

        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            independent_treatments=True,
            verbose=False,
        )

        pipeline = tuner.fit_best(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )

        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS

    def test_fit_model_at_index_independent_treatments(self, sample_data):
        """Test fit_model_at_index with independent treatment tuning results."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 15],
            "max_depth": [3, 4],
            "learning_rate": [0.1],
        }

        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=5,
            independent_treatments=True,
            verbose=False,
        )

        pipeline = tuner.fit_model_at_index(
            0,
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )

        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS


class TestTunerResultPerTreatment:
    """Tests for TunerResult with per-treatment params."""

    def test_to_dataframe_per_treatment(self):
        """Test to_dataframe flattens per-treatment dict-of-dicts correctly."""
        result = TunerResult(
            best_params={},
            best_score=0.5,
            all_results=[
                {
                    "control_params": {"n_estimators": 100},
                    "treatment_params": {
                        "treatment_A": {"n_estimators": 200, "max_depth": 4},
                        "treatment_B": {"n_estimators": 300, "max_depth": 6},
                    },
                    "score": 0.5,
                },
                {
                    "control_params": {"n_estimators": 150},
                    "treatment_params": {
                        "treatment_A": {"n_estimators": 250, "max_depth": 5},
                        "treatment_B": {"n_estimators": 350, "max_depth": 7},
                    },
                    "score": 0.4,
                },
            ],
        )
        df = result.to_dataframe()

        assert len(df) == EXPECTED_RESULTS_COUNT_2
        assert "control_n_estimators" in df.columns
        assert "treatment_treatment_A_n_estimators" in df.columns
        assert "treatment_treatment_A_max_depth" in df.columns
        assert "treatment_treatment_B_n_estimators" in df.columns
        assert "treatment_treatment_B_max_depth" in df.columns
        assert df.iloc[0]["score"] == EXPECTED_SCORE_HIGH


class TestTLearnerTunerSaveLoad:
    """Tests for TLearnerTuner save/load methods."""

    def test_save_not_tuned_raises(self, tmp_path):
        """Test save raises error when tune has not been called."""
        tuner = TLearnerTuner("control", ["treatment_A", "treatment_B"])
        with pytest.raises(ModelNotFittedError, match="Nothing to save"):
            tuner.save(tmp_path / "tuner")

    def test_save_and_load_roundtrip(self, sample_data, tmp_path):
        """Test that save then load preserves tuner state."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}
        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        path = tuner.save(tmp_path / "tuner")
        loaded = TLearnerTuner.load(path)

        assert loaded.control_name == tuner.control_name
        assert loaded.treatment_names == tuner.treatment_names
        assert loaded.random_seed == tuner.random_seed
        assert loaded.tuner_result.best_score == tuner.tuner_result.best_score
        assert loaded.tuner_result.best_params == tuner.tuner_result.best_params
        assert len(loaded.tuner_result.all_results) == len(tuner.tuner_result.all_results)

    def test_load_missing_file_raises(self, tmp_path):
        """Test load raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            TLearnerTuner.load(tmp_path / "nonexistent.joblib")

    def test_loaded_tuner_can_fit_best(self, sample_data, tmp_path):
        """Test that a loaded tuner can fit_best without re-tuning."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}
        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        path = tuner.save(tmp_path / "tuner")
        loaded = TLearnerTuner.load(path)

        pipeline = loaded.fit_best(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )
        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS

    def test_save_adds_joblib_extension(self, sample_data, tmp_path):
        """Test that save adds .joblib extension when absent."""
        tuner = TLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}
        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        path = tuner.save(tmp_path / "tuner_no_ext")
        assert path.suffix == ".joblib"
        assert path.exists()


class TestSLearnerTuner:
    """Tests for SLearnerTuner class."""

    def test_init_default_scorer(self):
        """Test initialization with default top_decile scorer."""
        tuner = SLearnerTuner("control", ["treatment_A", "treatment_B"])

        assert tuner.control_name == "control"
        assert tuner.treatment_names == ["treatment_A", "treatment_B"]
        assert tuner._scorer == top_decile_scorer

    def test_init_qini_scorer(self):
        """Test initialization with qini scorer."""
        tuner = SLearnerTuner("control", ["treatment_A", "treatment_B"], scoring="qini")

        assert tuner._scorer == qini_scorer

    def test_init_invalid_scorer(self):
        """Test initialization with invalid scorer raises error."""
        with pytest.raises(ValueError, match="Unknown scoring metric"):
            SLearnerTuner("control", ["treatment_A"], scoring="invalid")

    def test_tune(self, sample_data):
        """Test tuning with S-Learner."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 15],
            "max_depth": [3, 4],
            "learning_rate": [0.1],
        }

        result = tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=3,
            verbose=False,
        )

        assert isinstance(result, TunerResult)
        assert result.best_score > -np.inf
        assert len(result.all_results) == EXPECTED_RESULTS_COUNT_3

        # S-Learner should have flat params (no control/treatment split)
        assert "params" in result.all_results[0]
        assert "n_estimators" in result.best_params

    def test_fit_best(self, sample_data):
        """Test fitting with best parameters."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}

        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        pipeline = tuner.fit_best(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )

        # Should be able to predict
        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS


class TestSLearnerTunerFitModelAtIndex:
    """Tests for SLearnerTuner.fit_model_at_index."""

    def test_fit_model_at_index(self, sample_data):
        """Test fitting model at a specific index."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        param_grid = {
            "n_estimators": [10, 15],
            "max_depth": [3, 4],
            "learning_rate": [0.1],
        }

        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=5,
            verbose=False,
        )

        pipeline = tuner.fit_model_at_index(
            0,
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )

        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS

    def test_fit_model_at_index_invalid_index_negative(self, sample_data):
        """Test fit_model_at_index raises error for negative index."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        tuner.tuner_result = TunerResult(best_params={}, best_score=0.0, all_results=[])

        with pytest.raises(ValueError, match="Index out of range"):
            tuner.fit_model_at_index(
                -1,
                sample_data["X_train"],
                sample_data["t_train"],
                sample_data["y_train"],
            )

    def test_fit_model_at_index_invalid_index_too_large(self, sample_data):
        """Test fit_model_at_index raises error for index >= DEFAULT_TOP_N_MODELS."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        tuner.tuner_result = TunerResult(best_params={}, best_score=0.0, all_results=[])

        with pytest.raises(ValueError, match="Index out of range"):
            tuner.fit_model_at_index(
                DEFAULT_TOP_N_MODELS,
                sample_data["X_train"],
                sample_data["t_train"],
                sample_data["y_train"],
            )

    def test_fit_model_at_index_not_tuned(self, sample_data):
        """Test fit_model_at_index raises error when tuner has not been run."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )

        with pytest.raises(ModelNotFittedError, match="Tuner result is not set"):
            tuner.fit_model_at_index(
                0,
                sample_data["X_train"],
                sample_data["t_train"],
                sample_data["y_train"],
            )


class TestSLearnerTunerSaveLoad:
    """Tests for SLearnerTuner save/load methods."""

    def test_save_not_tuned_raises(self, tmp_path):
        """Test save raises error when tune has not been called."""
        tuner = SLearnerTuner("control", ["treatment_A", "treatment_B"])
        with pytest.raises(ModelNotFittedError, match="Nothing to save"):
            tuner.save(tmp_path / "tuner")

    def test_save_and_load_roundtrip(self, sample_data, tmp_path):
        """Test that save then load preserves tuner state."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}
        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        path = tuner.save(tmp_path / "tuner")
        loaded = SLearnerTuner.load(path)

        assert loaded.control_name == tuner.control_name
        assert loaded.treatment_names == tuner.treatment_names
        assert loaded.random_seed == tuner.random_seed
        assert loaded.tuner_result.best_score == tuner.tuner_result.best_score
        assert loaded.tuner_result.best_params == tuner.tuner_result.best_params
        assert len(loaded.tuner_result.all_results) == len(tuner.tuner_result.all_results)

    def test_load_missing_file_raises(self, tmp_path):
        """Test load raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            SLearnerTuner.load(tmp_path / "nonexistent.joblib")

    def test_loaded_tuner_can_fit_best(self, sample_data, tmp_path):
        """Test that a loaded tuner can fit_best without re-tuning."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}
        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        path = tuner.save(tmp_path / "tuner")
        loaded = SLearnerTuner.load(path)

        pipeline = loaded.fit_best(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
        )
        predictions = pipeline.predict(sample_data["X_val"])
        assert predictions.shape[0] == len(sample_data["X_val"])
        assert predictions.shape[1] == N_TREATMENTS

    def test_save_adds_joblib_extension(self, sample_data, tmp_path):
        """Test that save adds .joblib extension when absent."""
        tuner = SLearnerTuner(
            "control",
            ["treatment_A", "treatment_B"],
            random_seed=DEFAULT_RANDOM_SEED,
        )
        param_grid = {"n_estimators": [10], "max_depth": [3], "learning_rate": [0.1]}
        tuner.tune(
            sample_data["X_train"],
            sample_data["t_train"],
            sample_data["y_train"],
            sample_data["X_val"],
            sample_data["t_val"],
            sample_data["y_val"],
            param_grid=param_grid,
            n_iter=1,
            verbose=False,
        )

        path = tuner.save(tmp_path / "tuner_no_ext")
        assert path.suffix == ".joblib"
        assert path.exists()


class TestQiniScorer:
    """Tests for qini_scorer function."""

    def test_qini_scorer_returns_float(self, sample_data):
        """Test that qini_scorer returns a float score."""
        # Create fake predictions
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n = len(sample_data["t_val"])
        tau = rng.standard_normal((n, N_TREATMENTS)).astype(np.float32)

        score = qini_scorer(
            tau,
            sample_data["t_val"],
            sample_data["y_val"],
            "control",
            ("treatment_A", "treatment_B"),
        )

        assert isinstance(score, float)


class TestTopDecileScorer:
    """Tests for top_decile_scorer function."""

    def test_top_decile_scorer_returns_float(self, sample_data):
        """Test that top_decile_scorer returns a float score."""
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n = len(sample_data["t_val"])
        tau = rng.standard_normal((n, N_TREATMENTS)).astype(np.float32)

        score = top_decile_scorer(
            tau,
            sample_data["t_val"],
            sample_data["y_val"],
            "control",
            ("treatment_A", "treatment_B"),
        )

        assert isinstance(score, float)


class TestPublicExports:
    @pytest.mark.parametrize("tuner_cls", [SLearnerTuner, TLearnerTuner, TunerResult])
    def test_tuner_classes_exported_from_uplift(self, tuner_cls):
        import multilift.uplift

        assert getattr(multilift.uplift, tuner_cls.__name__) is tuner_cls
        assert tuner_cls.__name__ in multilift.uplift.__all__
