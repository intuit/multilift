import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression

from multilift.exceptions import ModelNotFittedError
from multilift.preproc import OneHotPreprocessor
from multilift.uplift.classifier import UpliftClassifierPipeline
from multilift.uplift.meta import SLearnerClassifier, TLearnerClassifier

# Test constants
DEFAULT_RANDOM_SEED = 42
TREATMENT_2_VALUE = 2
TREATMENT_3_VALUE = 3
TEST_SUBSET_SIZE = 10


@pytest.fixture(scope="module")
def sample_data():
    """Create sample data for testing with binary outcome."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    n_samples = 100

    # Features
    X = pd.DataFrame(
        {
            "feature1": rng.normal(0, 1, n_samples),
            "feature2": rng.normal(0, 1, n_samples),
            "categorical": rng.choice(["A", "B", "C"], n_samples),
            "binary": rng.choice([0, 1], n_samples),
        }
    )

    # Treatments (control=0, treatment1=1, treatment2=2)
    t = pd.Series(rng.choice([0, 1, 2], n_samples))

    # Binary outcomes - make treatment effect visible
    # Use logistic probability for conversion
    base_prob = 1 / (1 + np.exp(-(X["feature1"] + 0.5 * X["feature2"])))
    treatment_effect1 = np.where(t == 1, 0.1, 0)  # positive effect for treatment 1
    treatment_effect2 = np.where(t == TREATMENT_2_VALUE, 0.15, 0)  # positive effect for treatment 2
    prob = np.clip(base_prob + treatment_effect1 + treatment_effect2, 0, 1)
    y = pd.Series((rng.random(n_samples) < prob).astype(int))

    # Map treatments to names
    t_named = t.map({0: "control", 1: "treatment_A", 2: "treatment_B"})

    return X, t_named, y


@pytest.fixture(scope="module")
def sample_data_three_treatments():
    """Create sample data with three treatments for testing with binary outcome."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    n_samples = 100

    # Features
    X = pd.DataFrame(
        {
            "feature1": rng.normal(0, 1, n_samples),
            "feature2": rng.normal(0, 1, n_samples),
            "categorical": rng.choice(["A", "B", "C"], n_samples),
            "binary": rng.choice([0, 1], n_samples),
        }
    )

    # Treatments (control=0, treatment1=1, treatment2=2, treatment3=3)
    t = pd.Series(rng.choice([0, 1, 2, 3], n_samples))

    # Binary outcomes - make treatment effect visible
    base_prob = 1 / (1 + np.exp(-(X["feature1"] + 0.5 * X["feature2"])))
    treatment_effect1 = np.where(t == 1, 0.1, 0)
    treatment_effect2 = np.where(t == TREATMENT_2_VALUE, 0.15, 0)
    treatment_effect3 = np.where(t == TREATMENT_3_VALUE, 0.2, 0)
    prob = np.clip(base_prob + treatment_effect1 + treatment_effect2 + treatment_effect3, 0, 1)
    y = pd.Series((rng.random(n_samples) < prob).astype(int))

    # Map treatments to names
    t_named = t.map(
        {
            0: "control",
            1: "treatment_A",
            TREATMENT_2_VALUE: "treatment_B",
            TREATMENT_3_VALUE: "treatment_C",
        }
    )

    return X, t_named, y


@pytest.fixture(scope="module")
def fitted_pipeline(sample_data):
    """Create a fitted pipeline for testing."""
    X, t, y = sample_data
    pipeline = UpliftClassifierPipeline(
        "control",
        "treatment_A",
        "treatment_B",
        random_seed=DEFAULT_RANDOM_SEED,
        n_estimators=10,  # Small for faster tests
    )
    pipeline.fit(X, t, y)
    return pipeline


@pytest.fixture(scope="module")
def fitted_t_pipeline(sample_data):
    """Create a fitted T-learner pipeline for testing."""
    X, t, y = sample_data
    pipeline = UpliftClassifierPipeline(
        "control",
        "treatment_A",
        "treatment_B",
        model_type="T",
        random_seed=DEFAULT_RANDOM_SEED,
        n_estimators=10,  # Small for faster tests
    )
    pipeline.fit(X, t, y)
    return pipeline


class TestUpliftClassifierPipeline:
    """Test suite for UpliftClassifierPipeline."""

    def test_init_basic(self):
        """Test basic initialization."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A")

        assert pipeline._control_name == "control"
        assert pipeline._treatment_names == ["treatment_A"]
        assert pipeline._keep_cols is None
        assert pipeline._drop_cols is None
        assert pipeline._random_seed == DEFAULT_RANDOM_SEED
        assert pipeline._model is None
        assert pipeline._preprocessor is None

    def test_init_with_parameters(self):
        """Test initialization with parameters."""
        test_seed = 123
        test_estimators = 100
        test_lr = 0.05
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            keep_cols=["col1", "col2"],
            drop_cols=["col3"],
            random_seed=test_seed,
            model_type="S",
            n_estimators=test_estimators,
            learning_rate=test_lr,
        )

        assert pipeline._control_name == "control"
        assert pipeline._treatment_names == ["treatment_A", "treatment_B"]
        assert pipeline._keep_cols == ["col1", "col2"]
        assert pipeline._drop_cols == ["col3"]
        assert pipeline._random_seed == test_seed
        assert pipeline._model_type == "S"
        assert pipeline._model_params["n_estimators"] == test_estimators
        assert pipeline._model_params["learning_rate"] == test_lr

    def test_init_random_state_warning(self, caplog):
        """Test that random_state in model_params triggers warning."""
        UpliftClassifierPipeline(
            "control", "treatment_A", random_state=999, random_seed=DEFAULT_RANDOM_SEED
        )

        # Check that warning was logged
        assert "Random seed is set in model_params" in caplog.text

    def test_init_model_type_t(self):
        """Test initialization with T-learner model type."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B", model_type="T")
        assert pipeline._model_type == "T"

    def test_init_model_type_default(self):
        """Test that default model type is S."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A")
        assert pipeline._model_type == "S"

    def test_init_with_preprocessor(self, sample_data):
        """Test initialization with a pre-fitted preprocessor."""
        X, _, _ = sample_data
        preprocessor = OneHotPreprocessor()
        preprocessor.fit(X)

        pipeline = UpliftClassifierPipeline("control", "treatment_A", preprocessor=preprocessor)

        assert pipeline._preprocessor is preprocessor
        assert pipeline._preprocessor.is_fitted

    def test_init_lbm_verbosity(self):
        """Test initialization with lbm_verbosity parameter."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A", lbm_verbosity=0)
        assert pipeline._lbm_verbosity == 0

    def test_init_lbm_verbosity_default(self):
        """Test default lbm_verbosity is -1."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A")
        assert pipeline._lbm_verbosity == -1

    def test_repr(self):
        """Test string representation."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B")
        repr_str = repr(pipeline)

        assert "UpliftClassifierPipeline" in repr_str
        assert "control" in repr_str
        assert "treatment_A" in repr_str
        assert "treatment_B" in repr_str

    def test_properties_before_fitting(self):
        """Test properties before fitting."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A")

        assert pipeline.model is None
        assert pipeline.preprocessor is None
        assert pipeline.control_name == "control"
        assert pipeline.treatment_names == ["treatment_A"]

    def test_properties_after_fitting(self, fitted_pipeline):
        """Test properties after fitting."""
        assert fitted_pipeline.model is not None
        assert fitted_pipeline.preprocessor is not None
        assert isinstance(fitted_pipeline.preprocessor, OneHotPreprocessor)
        assert fitted_pipeline.control_name == "control"
        assert fitted_pipeline.treatment_names == ["treatment_A", "treatment_B"]

    def test_get_feature_names(self, fitted_pipeline):
        """Test get_feature_names method with raw parameter."""
        # Raw feature names (default)
        raw_names = fitted_pipeline.get_feature_names()
        assert isinstance(raw_names, list)
        assert len(raw_names) > 0

        # Transformed feature names
        transformed_names = fitted_pipeline.get_feature_names(raw=False)
        assert isinstance(transformed_names, list)
        assert len(transformed_names) > 0

    def test_preprocess_training(self, sample_data):
        """Test preprocessing during training."""
        X, _, _ = sample_data
        pipeline = UpliftClassifierPipeline("control", "treatment_A")

        # First preprocessing should create and fit preprocessor
        X_processed = pipeline.preprocess(X, training=True)

        assert pipeline._preprocessor is not None
        assert isinstance(X_processed, pd.DataFrame)
        assert X_processed.shape[0] == X.shape[0]  # Same number of rows

    def test_preprocess_inference(self, fitted_pipeline, sample_data):
        """Test preprocessing during inference."""
        X, _, _ = sample_data
        X_new = X.head(TEST_SUBSET_SIZE)  # Subset for inference

        X_processed = fitted_pipeline.preprocess(X_new, training=False)

        assert isinstance(X_processed, pd.DataFrame)
        assert X_processed.shape[0] == TEST_SUBSET_SIZE

    def test_preprocess_inference_not_fitted(self, sample_data):
        """Test preprocessing during inference."""
        X, t, y = sample_data
        X_new = X.head(TEST_SUBSET_SIZE)  # Subset for inference

        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            random_seed=DEFAULT_RANDOM_SEED,
            n_estimators=10,
        )
        pipeline.fit(X, t, y)
        pipeline.preprocessor = None
        with pytest.raises(ModelNotFittedError, match="Preprocessor is not fitted"):
            pipeline.preprocess(X_new, training=False)

    def test_preprocess_with_prefitted_preprocessor(self, sample_data):
        """Test that preprocess doesn't refit an already fitted preprocessor."""
        X, _, _ = sample_data
        preprocessor = OneHotPreprocessor()
        preprocessor.fit(X)

        pipeline = UpliftClassifierPipeline("control", "treatment_A", preprocessor=preprocessor)

        # Should use the pre-fitted preprocessor without refitting
        X_processed = pipeline.preprocess(X, training=True)
        assert isinstance(X_processed, pd.DataFrame)
        assert X_processed.shape[0] == X.shape[0]

    def test_fit(self, sample_data):
        """Test fit method."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control", "treatment_A", "treatment_B", random_seed=DEFAULT_RANDOM_SEED
        )

        result = pipeline.fit(X, t, y)

        # Should return self
        assert result is pipeline
        assert pipeline._model is not None
        assert pipeline._preprocessor is not None

    def test_fit_uses_native_s_learner(self, fitted_pipeline):
        """Test that fit creates a native SLearnerClassifier."""
        assert isinstance(fitted_pipeline._model, SLearnerClassifier)

    def test_fit_t_learner(self, sample_data):
        """Test fit method with T-learner."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="T",
            random_seed=DEFAULT_RANDOM_SEED,
        )

        result = pipeline.fit(X, t, y)

        # Should return self
        assert result is pipeline
        assert pipeline._model is not None
        assert pipeline._preprocessor is not None
        assert isinstance(pipeline._model, TLearnerClassifier)

    def test_fit_t_learner_separate_params(self, sample_data):
        """Test fit method with T-learner with separate learner parameters."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="T",
            random_seed=DEFAULT_RANDOM_SEED,
            control_learner_params={"n_estimators": 50, "learning_rate": 0.05},
            treatment_learner_params={"n_estimators": 100, "learning_rate": 0.1},
        )

        result = pipeline.fit(X, t, y)

        # Should return self and create T-learner
        assert result is pipeline
        assert pipeline._model is not None
        assert isinstance(pipeline._model, TLearnerClassifier)

    def test_fit_t_learner_per_treatment_params(self, sample_data):
        """Test fit method with T-learner with per-treatment hyperparameters."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="T",
            random_seed=DEFAULT_RANDOM_SEED,
            control_learner_params={"n_estimators": 50},
            treatment_learner_params={
                "treatment_A": {"n_estimators": 30, "learning_rate": 0.05},
                "treatment_B": {"n_estimators": 60, "learning_rate": 0.1},
            },
        )

        result = pipeline.fit(X, t, y)

        assert result is pipeline
        assert pipeline._model is not None
        assert isinstance(pipeline._model, TLearnerClassifier)

        # Verify predictions work
        predictions = pipeline.predict(X)
        assert predictions.shape == (X.shape[0], 2)

    def test_fit_x_learner_not_implemented(self, sample_data):
        """Test that X-learner raises NotImplementedError."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="X",
            random_seed=DEFAULT_RANDOM_SEED,
        )

        with pytest.raises(NotImplementedError, match="X-Learner is not implemented yet"):
            pipeline.fit(X, t, y)

    def test_fit_invalid_model_type(self, sample_data):
        """Test that invalid model_type raises ValueError."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="INVALID",
            random_seed=DEFAULT_RANDOM_SEED,
        )

        with pytest.raises(ValueError, match="Invalid model type: INVALID"):
            pipeline.fit(X, t, y)

    def test_predict_unfitted_raises_error(self, sample_data):
        """Test that predict raises error when model is not fitted."""
        X, _, _ = sample_data
        pipeline = UpliftClassifierPipeline("control", "treatment_A")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.predict(X)

    def test_predict_fitted(self, fitted_pipeline, sample_data):
        """Test predict method with fitted model."""
        X, _, _ = sample_data

        predictions = fitted_pipeline.predict(X)

        assert isinstance(predictions, pd.DataFrame)
        assert predictions.shape == (X.shape[0], 2)  # 2 treatments
        assert np.isfinite(predictions.values).all()  # All predictions should be finite

    def test_predict_t_learner(self, fitted_t_pipeline, sample_data):
        """Test predict method with T-learner."""
        X, _, _ = sample_data

        predictions = fitted_t_pipeline.predict(X)

        assert isinstance(predictions, pd.DataFrame)
        assert predictions.shape == (X.shape[0], 2)  # 2 treatments
        assert np.isfinite(predictions.values).all()  # All predictions should be finite

    def test_predict_with_treatment_idx(self, fitted_pipeline, sample_data):
        """Test predict method with treatment_idx parameter."""
        X, _, _ = sample_data

        # Predict for first treatment only
        predictions = fitted_pipeline.predict(X, treatment_idx=0)

        assert isinstance(predictions, pd.DataFrame)
        assert predictions.shape == (X.shape[0], 1)
        assert predictions.columns.tolist() == ["treatment_A"]
        assert np.isfinite(predictions.values).all()

    def test_predict_with_treatment_indices(self, fitted_pipeline, sample_data):
        """Test predict method with treatment_indices parameter."""
        X, _, _ = sample_data

        predictions = fitted_pipeline.predict(X, treatment_indices=[0])

        assert isinstance(predictions, pd.DataFrame)
        assert predictions.shape == (X.shape[0], 1)
        assert predictions.columns.tolist() == ["treatment_A"]
        assert np.isfinite(predictions.values).all()

        # Multiple indices
        predictions_multi = fitted_pipeline.predict(X, treatment_indices=[0, 1])

        assert predictions_multi.shape == (X.shape[0], 2)
        assert predictions_multi.columns.tolist() == ["treatment_A", "treatment_B"]

    def test_predict_mutual_exclusion(self, fitted_pipeline, sample_data):
        """Test that treatment_idx and treatment_indices are mutually exclusive."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="Only one of treatment_idx or treatment_indices"):
            fitted_pipeline.predict(X, treatment_idx=0, treatment_indices=[0])

    def test_predict_with_invalid_treatment_idx(self, fitted_pipeline, sample_data):
        """Test predict method raises error for invalid treatment_idx."""
        X, _, _ = sample_data

        with pytest.raises(IndexError, match="Invalid treatment indices"):
            fitted_pipeline.predict(X, treatment_idx=5)

        with pytest.raises(IndexError, match="Invalid treatment indices"):
            fitted_pipeline.predict(X, treatment_idx=-1)

    def test_policy_unfitted_raises_error(self, sample_data):
        """Test that policy raises error when model is not fitted."""
        X, _, _ = sample_data
        pipeline = UpliftClassifierPipeline("control", "treatment_A")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.policy(X)

    def test_policy_with_three_treatments(self, sample_data_three_treatments):
        """Test that policy works correctly with three treatments."""
        X, t, y = sample_data_three_treatments
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B", "treatment_C")
        pipeline.fit(X, t, y)

        result_df = pipeline.policy(X)

        # Should return a DataFrame with all treatments
        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]

        # Check expected columns: 3 treatment uplifts + max_uplift + policy
        expected_cols = {"treatment_A", "treatment_B", "treatment_C", "max_uplift", "policy"}
        assert set(result_df.columns) == expected_cols

        # Check policy column contains valid recommendations
        unique_policies = set(result_df["policy"])
        expected_policies = {"control", "treatment_A", "treatment_B", "treatment_C"}
        assert unique_policies.issubset(expected_policies)

    def test_policy_fitted(self, fitted_pipeline, sample_data):
        """Test policy method with fitted model."""
        X, _, _ = sample_data

        result_df = fitted_pipeline.policy(X)

        # Should return a DataFrame
        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]

        # Check expected columns: treatment uplifts + max_uplift + policy
        expected_cols = {"treatment_A", "treatment_B", "max_uplift", "policy"}
        assert set(result_df.columns) == expected_cols

        # Check policy column contains valid recommendations
        unique_policies = set(result_df["policy"])
        expected_policies = {"control", "treatment_A", "treatment_B"}
        assert unique_policies.issubset(expected_policies)

        # Check that max_uplift is non-negative (or zero if no positive uplift)
        assert (result_df["max_uplift"] >= 0).all()

    def test_policy_with_custom_parameters(self, fitted_pipeline, sample_data):
        """Test policy method with custom control_name and recipe_names."""
        X, _, _ = sample_data
        custom_control = "custom_control"
        custom_recipes = ["recipe_1", "recipe_2"]

        result_df = fitted_pipeline.policy(
            X, control_name=custom_control, recipe_names=custom_recipes
        )

        # Check that custom recipe names are used as column names
        expected_cols = {"recipe_1", "recipe_2", "max_uplift", "policy"}
        assert set(result_df.columns) == expected_cols

        # Check that custom control name can appear in policies
        unique_policies = set(result_df["policy"])
        expected_policies = {"custom_control", "recipe_1", "recipe_2"}
        assert unique_policies.issubset(expected_policies)

    def test_policy_decision_logic(self, fitted_pipeline, sample_data):
        """Test that policy makes correct decisions based on uplift values."""
        X, _, _ = sample_data

        result_df = fitted_pipeline.policy(X)

        # For each row, verify the policy logic
        for idx, row in result_df.iterrows():
            treatment_a_uplift = row["treatment_A"]
            treatment_b_uplift = row["treatment_B"]
            max_uplift = row["max_uplift"]
            policy = row["policy"]

            # Max uplift should be the maximum of positive uplifts or 0
            expected_max = max(0, treatment_a_uplift, treatment_b_uplift)
            assert np.isclose(max_uplift, expected_max), f"Row {idx}: max_uplift mismatch"

            # Policy logic verification
            if max_uplift == 0:
                # No positive uplift, should recommend control
                assert policy == "control"
            elif treatment_a_uplift >= treatment_b_uplift and treatment_a_uplift > 0:
                # Treatment A has highest positive uplift
                assert policy == "treatment_A"
            elif treatment_b_uplift > treatment_a_uplift and treatment_b_uplift > 0:
                # Treatment B has highest positive uplift
                assert policy == "treatment_B"

    def test_policy_single_treatment(self):
        """Test policy method with a single treatment."""
        # Create data with single treatment
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n_samples = 100
        X = pd.DataFrame(
            {
                "feature1": rng.normal(0, 1, n_samples),
                "feature2": rng.normal(0, 1, n_samples),
                "categorical": rng.choice(["A", "B", "C"], n_samples),
            }
        )
        t = pd.Series(rng.choice([0, 1], n_samples)).map({0: "control", 1: "treatment_A"})
        base_prob = 1 / (1 + np.exp(-(X["feature1"] + 0.5 * X["feature2"])))
        treatment_effect = np.where(t == "treatment_A", 0.1, 0)
        prob = np.clip(base_prob + treatment_effect, 0, 1)
        y = pd.Series((rng.random(n_samples) < prob).astype(int))

        # Create pipeline with only 1 treatment
        pipeline = UpliftClassifierPipeline(
            "control", "treatment_A", random_seed=DEFAULT_RANDOM_SEED, n_estimators=10
        )
        pipeline.fit(X, t, y)

        result_df = pipeline.policy(X)

        # Should return a DataFrame
        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]

        # Check expected columns: treatment uplift + max_uplift + policy
        expected_cols = {"treatment_A", "max_uplift", "policy"}
        assert set(result_df.columns) == expected_cols

        # Check policy column contains valid recommendations
        unique_policies = set(result_df["policy"])
        expected_policies = {"control", "treatment_A"}
        assert unique_policies.issubset(expected_policies)

        # Check that max_uplift is non-negative (or zero if no positive uplift)
        assert (result_df["max_uplift"] >= 0).all()

    def test_policy_single_treatment_decision_logic(self):
        """Test that single treatment policy makes correct decisions based on uplift values."""
        # Create data with single treatment
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n_samples = 100
        X = pd.DataFrame(
            {
                "feature1": rng.normal(0, 1, n_samples),
                "feature2": rng.normal(0, 1, n_samples),
                "categorical": rng.choice(["A", "B", "C"], n_samples),
            }
        )
        t = pd.Series(rng.choice([0, 1], n_samples)).map({0: "control", 1: "treatment_A"})
        base_prob = 1 / (1 + np.exp(-(X["feature1"] + 0.5 * X["feature2"])))
        treatment_effect = np.where(t == "treatment_A", 0.1, 0)
        prob = np.clip(base_prob + treatment_effect, 0, 1)
        y = pd.Series((rng.random(n_samples) < prob).astype(int))

        pipeline = UpliftClassifierPipeline(
            "control", "treatment_A", random_seed=DEFAULT_RANDOM_SEED, n_estimators=10
        )
        pipeline.fit(X, t, y)

        result_df = pipeline.policy(X)

        # For each row, verify the policy logic
        for idx, row in result_df.iterrows():
            treatment_uplift = row["treatment_A"]
            max_uplift = row["max_uplift"]
            policy = row["policy"]

            # Max uplift should be the maximum of treatment uplift and 0
            expected_max = max(0, treatment_uplift)
            assert np.isclose(max_uplift, expected_max), f"Row {idx}: max_uplift mismatch"

            # Policy logic verification for single treatment
            if treatment_uplift > 0:
                assert policy == "treatment_A", f"Row {idx}: expected treatment_A"
            else:
                assert policy == "control", f"Row {idx}: expected control"

    def test_policy_threshold_negative_raises_error(self, fitted_pipeline, sample_data):
        """Test that policy raises error for negative threshold."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="Threshold must be non-negative"):
            fitted_pipeline.policy(X, threshold=-0.1)

    def test_policy_per_recipe_threshold(self, fitted_pipeline, sample_data):
        """Test policy with per-recipe threshold dict."""
        X, _, _ = sample_data

        threshold = {"treatment_A": 0.05, "treatment_B": 0.1}
        result_df = fitted_pipeline.policy(X, threshold=threshold)

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]
        expected_cols = {"treatment_A", "treatment_B", "max_uplift", "policy"}
        assert set(result_df.columns) == expected_cols

        # Check policies are valid
        unique_policies = set(result_df["policy"])
        assert unique_policies.issubset({"control", "treatment_A", "treatment_B"})

    def test_policy_per_recipe_threshold_unknown_name(self, fitted_pipeline, sample_data):
        """Test that unknown recipe names in threshold dict raises error."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="Unknown recipe names in threshold"):
            fitted_pipeline.policy(X, threshold={"unknown_recipe": 0.1})

    def test_policy_per_recipe_threshold_negative_value(self, fitted_pipeline, sample_data):
        """Test that negative values in threshold dict raises error."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="All threshold values must be non-negative"):
            fitted_pipeline.policy(X, threshold={"treatment_A": -0.1})

    def test_policy_threshold_two_treatments(self, fitted_pipeline, sample_data):
        """Test policy with threshold for two treatments."""
        X, _, _ = sample_data

        # Get results with default threshold (0.0)
        result_default = fitted_pipeline.policy(X)

        # Get results with a higher threshold
        threshold = 0.1
        result_with_threshold = fitted_pipeline.policy(X, threshold=threshold)

        # Both should have same columns
        assert set(result_default.columns) == set(result_with_threshold.columns)

        # Verify threshold logic: with higher threshold, more rows should be control
        control_count_default = (result_default["policy"] == "control").sum()
        control_count_threshold = (result_with_threshold["policy"] == "control").sum()
        assert control_count_threshold >= control_count_default

        # Verify decision logic for each row
        for idx, row in result_with_threshold.iterrows():
            max_uplift = row["max_uplift"]
            policy = row["policy"]

            if max_uplift <= threshold:
                assert (
                    policy == "control"
                ), f"Row {idx}: expected control when max_uplift <= threshold"

    def test_policy_threshold_single_treatment(self):
        """Test policy with threshold for single treatment."""
        # Create data with single treatment
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n_samples = 100
        X = pd.DataFrame(
            {
                "feature1": rng.normal(0, 1, n_samples),
                "feature2": rng.normal(0, 1, n_samples),
                "categorical": rng.choice(["A", "B", "C"], n_samples),
            }
        )
        t = pd.Series(rng.choice([0, 1], n_samples)).map({0: "control", 1: "treatment_A"})
        base_prob = 1 / (1 + np.exp(-(X["feature1"] + 0.5 * X["feature2"])))
        treatment_effect = np.where(t == "treatment_A", 0.1, 0)
        prob = np.clip(base_prob + treatment_effect, 0, 1)
        y = pd.Series((rng.random(n_samples) < prob).astype(int))

        pipeline = UpliftClassifierPipeline(
            "control", "treatment_A", random_seed=DEFAULT_RANDOM_SEED, n_estimators=10
        )
        pipeline.fit(X, t, y)

        # Get results with default threshold (0.0)
        result_default = pipeline.policy(X)

        # Get results with a higher threshold
        threshold = 0.05
        result_with_threshold = pipeline.policy(X, threshold=threshold)

        # With higher threshold, more rows should be control
        control_count_default = (result_default["policy"] == "control").sum()
        control_count_threshold = (result_with_threshold["policy"] == "control").sum()
        assert control_count_threshold >= control_count_default

        # Verify decision logic for each row
        for idx, row in result_with_threshold.iterrows():
            treatment_uplift = row["treatment_A"]
            max_uplift = row["max_uplift"]
            policy = row["policy"]

            # Max uplift should still be max(0, treatment_uplift)
            expected_max = max(0, treatment_uplift)
            assert np.isclose(max_uplift, expected_max), f"Row {idx}: max_uplift mismatch"

            # Policy logic with threshold
            if treatment_uplift > threshold:
                assert policy == "treatment_A", f"Row {idx}: expected treatment_A"
            else:
                assert policy == "control", f"Row {idx}: expected control"

    def test_policy_single_emits_deprecation_warning(self, fitted_pipeline, sample_data):
        """Test that policy_single emits a DeprecationWarning."""
        X, _, _ = sample_data

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fitted_pipeline.policy_single(X, treatment_idx=0)
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) == 1
            assert "policy_single is deprecated" in str(deprecation_warnings[0].message)

    def test_policy_single(self, fitted_pipeline, sample_data):
        """Test policy_single method delegates to policy_subset."""
        X, _, _ = sample_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result_df = fitted_pipeline.policy_single(X, treatment_idx=0)

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]
        assert set(result_df.columns) == {"treatment_A", "max_uplift", "policy"}

        unique_policies = set(result_df["policy"])
        assert unique_policies.issubset({"control", "treatment_A"})
        assert (result_df["max_uplift"] >= 0).all()

    def test_policy_single_with_threshold(self, fitted_pipeline, sample_data):
        """Test policy_single method with threshold."""
        X, _, _ = sample_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result_default = fitted_pipeline.policy_single(X, treatment_idx=0)
            result_with_threshold = fitted_pipeline.policy_single(X, treatment_idx=0, threshold=0.1)

        # Higher threshold should result in more control recommendations
        control_count_default = (result_default["policy"] == "control").sum()
        control_count_threshold = (result_with_threshold["policy"] == "control").sum()
        assert control_count_threshold >= control_count_default

    def test_policy_subset_single(self, fitted_pipeline, sample_data):
        """Test policy_subset with a single treatment."""
        X, _, _ = sample_data

        result_df = fitted_pipeline.policy_subset(X, treatment_indices=[0])

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]
        assert set(result_df.columns) == {"treatment_A", "max_uplift", "policy"}
        unique_policies = set(result_df["policy"])
        assert unique_policies.issubset({"control", "treatment_A"})

    def test_policy_subset_multiple(self, fitted_pipeline, sample_data):
        """Test policy_subset with multiple treatments."""
        X, _, _ = sample_data

        result_df = fitted_pipeline.policy_subset(X, treatment_indices=[0, 1])

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]
        assert set(result_df.columns) == {"treatment_A", "treatment_B", "max_uplift", "policy"}

    def test_policy_subset_with_threshold_dict(self, fitted_pipeline, sample_data):
        """Test policy_subset with per-recipe threshold dict."""
        X, _, _ = sample_data

        result_df = fitted_pipeline.policy_subset(
            X,
            treatment_indices=[0, 1],
            threshold={"treatment_A": 0.05, "treatment_B": 0.1},
        )

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == X.shape[0]

    def test_policy_subset_empty_raises_error(self, fitted_pipeline, sample_data):
        """Test policy_subset raises error for empty treatment_indices."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="treatment_indices cannot be empty"):
            fitted_pipeline.policy_subset(X, treatment_indices=[])

    def test_evaluate_unfitted_raises_error(self, sample_data):
        """Test that evaluate raises error when model is not fitted."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.evaluate(X, t, y)

    def test_evaluate_fitted(self, fitted_pipeline, sample_data):
        """Test evaluate method with fitted model."""
        X, t, y = sample_data

        qini_auc, qini_df = fitted_pipeline.evaluate(X, t, y)

        assert isinstance(qini_auc, float)
        assert isinstance(qini_df, pd.DataFrame)
        assert np.isfinite(qini_auc)
        assert not qini_df.empty

    def test_plot_unfitted_raises_error(self, sample_data):
        """Test that plot raises error when model is not fitted."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.plot(X, t, y)

    @patch("multilift.uplift.classifier.UpliftExploreEvaluator")
    def test_plot_fitted(self, mock_evaluator_class, fitted_pipeline, sample_data):
        """Test plot method with fitted model."""
        X, t, y = sample_data

        # Mock the evaluator instance and its method
        mock_axes = plt.figure().add_subplot(111)
        mock_evaluator = mock_evaluator_class.return_value
        mock_evaluator.plot_binned_actual_uplift.return_value = mock_axes

        result = fitted_pipeline.plot(X, t, y, name="Test Plot")

        assert result is mock_axes
        mock_evaluator.plot_binned_actual_uplift.assert_called_once()
        # Check that title was passed correctly
        _args, kwargs = mock_evaluator.plot_binned_actual_uplift.call_args
        assert kwargs.get("title") == "Test Plot"

    def test_plot_with_treatment_names_filter(self, fitted_pipeline, sample_data):
        """Test plot method with treatment_names subset filtering."""
        X, t, y = sample_data

        with patch("multilift.uplift.classifier.UpliftExploreEvaluator") as mock_evaluator_class:
            mock_axes = plt.figure().add_subplot(111)
            mock_evaluator = mock_evaluator_class.return_value
            mock_evaluator.plot_binned_actual_uplift.return_value = mock_axes

            result = fitted_pipeline.plot(X, t, y, treatment_names=["treatment_A"])

            assert result is mock_axes
            mock_evaluator_class.assert_called_once_with("control", "treatment_A")

    def test_plot_invalid_treatment_names(self, fitted_pipeline, sample_data):
        """Test plot raises error for invalid treatment_names."""
        X, t, y = sample_data

        with pytest.raises(ValueError, match="treatment_names must be a subset"):
            fitted_pipeline.plot(X, t, y, treatment_names=["nonexistent"])

    def test_shap_native(self, fitted_pipeline, sample_data):
        """Test that native SHAP path works for SLearnerClassifier."""
        X, _, _ = sample_data

        shap_values = fitted_pipeline.shap(X, show=False)

        assert isinstance(shap_values, dict)
        assert len(shap_values) > 0
        for key, values in shap_values.items():
            assert isinstance(values, np.ndarray)
            assert values.shape[0] == X.shape[0]

    def test_shap_native_t_learner(self, fitted_t_pipeline, sample_data):
        """Test that native SHAP path works for TLearnerClassifier."""
        X, _, _ = sample_data

        shap_values = fitted_t_pipeline.shap(X, show=False)

        assert isinstance(shap_values, dict)
        assert len(shap_values) > 0
        for key, values in shap_values.items():
            assert isinstance(values, np.ndarray)
            assert values.shape[0] == X.shape[0]

    def test_save_unfitted_raises_error(self, sample_data):
        """Test that save raises error when model is not fitted."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.save("test_model.joblib", "1.0.0")

    def test_save_and_load(self, fitted_pipeline, sample_data):
        """Test save and load functionality."""
        X, _, _ = sample_data

        # Test predictions before save
        predictions_before = fitted_pipeline.predict(X)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Save model
            model_path = Path(temp_dir) / "test_model.joblib"
            saved_path = fitted_pipeline.save(model_path, "1.0.0")

            assert saved_path.exists()
            assert saved_path == model_path

            # Load model
            loaded_pipeline = UpliftClassifierPipeline.load(saved_path)

            # Test that loaded model has same configuration
            assert loaded_pipeline._control_name == fitted_pipeline._control_name
            assert loaded_pipeline._treatment_names == fitted_pipeline._treatment_names
            assert loaded_pipeline._random_seed == fitted_pipeline._random_seed

            # Test that predictions are the same
            predictions_after = loaded_pipeline.predict(X)
            pd.testing.assert_frame_equal(predictions_before, predictions_after)

    def test_save_with_compression(self, fitted_pipeline):
        """Test save with different compression levels."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test no compression
            model_path1 = Path(temp_dir) / "model_no_compress"
            fitted_pipeline.save(model_path1, version="1.0.0", compress=False)

            # Test high compression
            model_path2 = Path(temp_dir) / "model_high_compress"
            fitted_pipeline.save(model_path2, version="1.1.0", compress=9)

            assert model_path1.with_suffix(".joblib").exists()
            assert model_path2.with_suffix(".joblib").exists()

    def test_save_creates_directory(self, fitted_pipeline):
        """Test that save creates parent directories."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "nested" / "dir" / "model.joblib"
            saved_path = fitted_pipeline.save(model_path, "1.0.0")

            assert saved_path.exists()
            assert saved_path.parent.exists()

    def test_load_nonexistent_file(self):
        """Test loading from non-existent file."""
        with pytest.raises(FileNotFoundError, match="Model file not found"):
            UpliftClassifierPipeline.load("nonexistent_model.joblib")

    def test_load_corrupted_file(self):
        """Test loading from corrupted file."""
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as temp_file:
            # Write invalid data
            temp_file.write(b"corrupted data")
            temp_file.flush()

            with pytest.raises(ValueError, match="Failed to load model"):
                UpliftClassifierPipeline.load(temp_file.name)

    def test_property_setters(self):
        """Test property setters."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A")

        # Create mock objects
        mock_preprocessor = OneHotPreprocessor()
        from lightgbm import LGBMClassifier

        mock_s_model = SLearnerClassifier(learner=LGBMClassifier(), control_name="control")
        mock_t_model = TLearnerClassifier(learner=LGBMClassifier(), control_name="control")

        # Test setters with S-learner
        pipeline.preprocessor = mock_preprocessor
        pipeline.model = mock_s_model

        assert pipeline.preprocessor is mock_preprocessor
        assert pipeline.model is mock_s_model

        # Test setter with T-learner
        pipeline.model = mock_t_model
        assert pipeline.model is mock_t_model


class TestClassifierEdgeCases:
    """Tests for edge cases in UpliftClassifierPipeline."""

    def test_init_nested_list_treatment_names_raises(self):
        """Test that nested list treatment names raises TypeError."""
        with pytest.raises(TypeError, match="Treatment_names should not be nested lists"):
            UpliftClassifierPipeline("control", ["treatment_A"])

    def test_version_property(self, sample_data):
        """Test version property getter and setter."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            random_seed=DEFAULT_RANDOM_SEED,
            n_estimators=10,
        )
        pipeline.fit(X, t, y)
        assert pipeline.version is None
        pipeline.version = "2.0.0"
        assert pipeline.version == "2.0.0"

    def test_get_feature_names_no_preprocessor(self):
        """Test get_feature_names raises when preprocessor is not initialized."""
        pipeline = UpliftClassifierPipeline("control", "treatment_A")
        with pytest.raises(RuntimeError, match="Preprocess is not initialized"):
            pipeline.get_feature_names()

    def test_policy_wrong_recipe_names_length(self, fitted_pipeline, sample_data):
        """Test policy raises when recipe_names length doesn't match."""
        X, _, _ = sample_data
        with pytest.raises(ValueError, match="Recipe names must match"):
            fitted_pipeline.policy(X, recipe_names=["only_one"])

    def test_policy_subset_wrong_recipe_names_length(self, fitted_pipeline, sample_data):
        """Test policy_subset raises when recipe_names length doesn't match."""
        X, _, _ = sample_data
        with pytest.raises(ValueError, match="recipe_names length"):
            fitted_pipeline.policy_subset(X, treatment_indices=[0, 1], recipe_names=["only_one"])

    @patch("multilift.uplift.classifier.plot_uplift_bins")
    def test_plot_uplift_bins(self, mock_plot, fitted_pipeline, sample_data):
        """Test plot_uplift_bins method."""
        X, t, y = sample_data
        mock_axes = plt.figure().add_subplot(111)
        mock_plot.return_value = mock_axes

        result = fitted_pipeline.plot_uplift_bins(X, t, y)
        assert result is mock_axes
        mock_plot.assert_called_once()

    def test_load_nested_list_treatment_names(self, fitted_pipeline, sample_data, tmp_path):
        """Test load handles nested list treatment names from legacy saves."""
        X, _, _ = sample_data
        import joblib

        # Save with nested list treatment names (legacy format)
        state = {
            "control_name": "control",
            "treatment_names": [["treatment_A"], ["treatment_B"]],
            "keep_cols": None,
            "drop_cols": None,
            "model_params": {},
            "model_type": "S",
            "random_seed": DEFAULT_RANDOM_SEED,
            "preprocessor": fitted_pipeline.preprocessor,
            "model": fitted_pipeline.model,
            "version": "1.0.0",
            "class_name": "UpliftClassifierPipeline",
        }
        filepath = tmp_path / "legacy_model.joblib"
        joblib.dump(state, filepath)

        loaded = UpliftClassifierPipeline.load(filepath)
        assert loaded._treatment_names == ["treatment_A", "treatment_B"]
        predictions = loaded.predict(X)
        assert predictions.shape == (X.shape[0], 2)


class TestApplyThreshold:
    """Tests for the shared _apply_threshold utility."""

    def test_scalar_threshold(self):
        """Test scalar threshold path."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.3, 0.1], [-0.1, 0.05], [0.5, 0.6]])
        names = np.array(["T1", "T2"])
        result = _apply_threshold(tau, names, "control", 0.0)

        assert result.name == "policy"
        assert len(result) == len(tau)
        assert result.iloc[0] == "T1"  # 0.3 > 0.1
        assert result.iloc[2] == "T2"  # 0.6 > 0.5

    def test_scalar_threshold_filters(self):
        """Test scalar threshold filters low uplifts."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.05], [0.2], [-0.1]])
        names = np.array(["T1"])
        result = _apply_threshold(tau, names, "control", 0.1)

        assert result.iloc[0] == "control"  # 0.05 <= 0.1
        assert result.iloc[1] == "T1"  # 0.2 > 0.1
        assert result.iloc[2] == "control"  # -0.1 <= 0.1

    def test_dict_threshold(self):
        """Test dict threshold path."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.3, 0.08], [0.04, 0.15]])
        names = np.array(["T1", "T2"])
        result = _apply_threshold(tau, names, "control", {"T1": 0.05, "T2": 0.1})

        assert result.iloc[0] == "T1"  # T1: 0.3>=0.05, T2: 0.08<0.1 → T1
        assert result.iloc[1] == "T2"  # T1: 0.04<0.05, T2: 0.15>=0.1 → T2

    def test_dict_threshold_none_eligible(self):
        """Test dict threshold when no treatment qualifies."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.01, 0.02]])
        names = np.array(["T1", "T2"])
        result = _apply_threshold(tau, names, "control", {"T1": 0.5, "T2": 0.5})

        assert result.iloc[0] == "control"

    def test_dict_threshold_missing_key_defaults_to_zero(self):
        """Test dict threshold with missing key defaults cutoff to 0."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.3, 0.01]])
        names = np.array(["T1", "T2"])
        # Only T1 has a cutoff; T2 defaults to 0.0
        result = _apply_threshold(tau, names, "control", {"T1": 0.5})

        # T1: 0.3 < 0.5 → ineligible; T2: 0.01 >= 0.0 → eligible
        assert result.iloc[0] == "T2"

    def test_dict_threshold_unknown_name_raises(self):
        """Test dict threshold with unknown recipe name raises."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.1]])
        names = np.array(["T1"])
        with pytest.raises(ValueError, match="Unknown recipe names"):
            _apply_threshold(tau, names, "control", {"UNKNOWN": 0.1})

    def test_dict_threshold_negative_value_raises(self):
        """Test dict threshold with negative value raises."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.1]])
        names = np.array(["T1"])
        with pytest.raises(ValueError, match="All threshold values must be non-negative"):
            _apply_threshold(tau, names, "control", {"T1": -0.1})

    def test_scalar_negative_threshold_raises(self):
        """Test scalar negative threshold raises."""
        from multilift.uplift._utils import _apply_threshold

        tau = np.array([[0.1]])
        names = np.array(["T1"])
        with pytest.raises(ValueError, match="Threshold must be non-negative"):
            _apply_threshold(tau, names, "control", -1.0)


class TestSLearnerClassifierUnit:
    """Direct unit tests for SLearnerClassifier."""

    @pytest.fixture
    def clf_data(self):
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n = 200
        X = rng.normal(size=(n, 3))
        t = rng.choice(["control", "T1", "T2"], n)
        base = 1 / (1 + np.exp(-X[:, 0]))
        effect = np.where(t == "T1", 0.15, np.where(t == "T2", 0.1, 0.0))
        y = (rng.random(n) < np.clip(base + effect, 0, 1)).astype(int)
        return X, t, y

    def test_is_fitted_before_and_after(self, clf_data):
        from lightgbm import LGBMClassifier

        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        assert not model.is_fitted

        X, t, y = clf_data
        model.fit(X, t, y)
        assert model.is_fitted

    def test_predict_not_fitted_raises(self):
        from lightgbm import LGBMClassifier

        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        with pytest.raises(ModelNotFittedError):
            model.predict(np.array([[1, 2, 3]]))

    def test_fit_predict(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)
        tau = model.predict(X)

        assert tau.shape == (X.shape[0], 2)  # T1 and T2
        assert np.isfinite(tau).all()

    def test_fit_with_pandas(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        model.fit(pd.DataFrame(X), pd.Series(t), pd.Series(y))
        tau = model.predict(pd.DataFrame(X))
        assert tau.shape == (X.shape[0], 2)

    def test_get_shap_values(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)
        shap_dict = model.get_shap_values(X)

        assert isinstance(shap_dict, dict)
        assert len(shap_dict) == len(model.t_groups)
        for group, values in shap_dict.items():
            assert values.shape == (X.shape[0], X.shape[1])

    def test_get_shap_values_not_fitted_raises(self):
        from lightgbm import LGBMClassifier

        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        with pytest.raises(ModelNotFittedError):
            model.get_shap_values(np.array([[1, 2, 3]]))

    @patch("multilift.uplift.meta._slearner_classifier.plt")
    def test_plot_shap_values(self, mock_plt, clf_data, tmp_path):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)

        model.plot_shap_values(X, features=["f1", "f2", "f3"], show=False, save_dir=tmp_path)
        assert mock_plt.figure.called

    @patch("multilift.uplift.meta._slearner_classifier.plt")
    def test_plot_shap_values_auto_compute(self, mock_plt, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)
        # Don't pass shap_dict — let it compute automatically
        model.plot_shap_values(X, show=False)
        assert mock_plt.figure.called


class TestTLearnerClassifierUnit:
    """Direct unit tests for TLearnerClassifier."""

    @pytest.fixture
    def clf_data(self):
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n = 200
        X = rng.normal(size=(n, 3))
        t = rng.choice(["control", "T1", "T2"], n)
        base = 1 / (1 + np.exp(-X[:, 0]))
        effect = np.where(t == "T1", 0.15, np.where(t == "T2", 0.1, 0.0))
        y = (rng.random(n) < np.clip(base + effect, 0, 1)).astype(int)
        return X, t, y

    def test_constructor_validation(self):
        with pytest.raises(ValueError, match="Provide either"):
            TLearnerClassifier(control_name="control")

    def test_is_fitted_before_and_after(self, clf_data):
        from lightgbm import LGBMClassifier

        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        assert not model.is_fitted
        X, t, y = clf_data
        model.fit(X, t, y)
        assert model.is_fitted

    def test_t_groups_not_fitted_raises(self):
        from lightgbm import LGBMClassifier

        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        with pytest.raises(ModelNotFittedError):
            _ = model.t_groups

    def test_predict_not_fitted_raises(self):
        from lightgbm import LGBMClassifier

        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        with pytest.raises(ModelNotFittedError):
            model.predict(np.array([[1, 2, 3]]))

    def test_fit_predict_shared_learner(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)
        tau = model.predict(X)

        assert tau.shape == (X.shape[0], 2)
        assert np.isfinite(tau).all()

    def test_fit_predict_per_treatment_learners(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(
            control_name="control",
            control_learner=LGBMClassifier(n_estimators=5),
            treatment_learners={
                "T1": LGBMClassifier(n_estimators=8),
                "T2": LGBMClassifier(n_estimators=12),
            },
        )
        model.fit(X, t, y)
        tau = model.predict(X)
        assert tau.shape == (X.shape[0], 2)

    def test_fit_predict_shared_treatment_learner(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(
            control_name="control",
            control_learner=LGBMClassifier(n_estimators=5),
            treatment_learners=LGBMClassifier(n_estimators=10),
        )
        model.fit(X, t, y)
        tau = model.predict(X)
        assert tau.shape == (X.shape[0], 2)

    def test_fit_with_pandas(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        model.fit(pd.DataFrame(X), pd.Series(t), pd.Series(y))
        tau = model.predict(pd.DataFrame(X))
        assert tau.shape == (X.shape[0], 2)

    def test_get_shap_values(self, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)
        shap_dict = model.get_shap_values(X)

        assert isinstance(shap_dict, dict)
        assert len(shap_dict) == len(model.t_groups)
        for group, values in shap_dict.items():
            assert values.shape == (X.shape[0], X.shape[1])

    def test_get_shap_values_not_fitted_raises(self):
        from lightgbm import LGBMClassifier

        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        with pytest.raises(ModelNotFittedError):
            model.get_shap_values(np.array([[1, 2, 3]]))

    @patch("multilift.uplift.meta._tlearner_classifier.plt")
    def test_plot_shap_values(self, mock_plt, clf_data, tmp_path):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)

        model.plot_shap_values(X, features=["f1", "f2", "f3"], show=False, save_dir=tmp_path)
        assert mock_plt.figure.called

    @patch("multilift.uplift.meta._tlearner_classifier.plt")
    def test_plot_shap_values_auto_compute(self, mock_plt, clf_data):
        from lightgbm import LGBMClassifier

        X, t, y = clf_data
        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=10))
        model.fit(X, t, y)
        model.plot_shap_values(X, show=False)
        assert mock_plt.figure.called

    def test_resolve_treatment_missing_group_raises(self):
        from lightgbm import LGBMClassifier

        model = TLearnerClassifier(
            control_name="control",
            control_learner=LGBMClassifier(n_estimators=5),
            treatment_learners={"T1": LGBMClassifier(n_estimators=5)},
        )
        with pytest.raises(ValueError, match="No learner found for treatment group"):
            model._resolve_treatment_learner("T_UNKNOWN")


class TestUpliftClassifierPipelineIntegration:
    """Integration tests for UpliftClassifierPipeline."""

    def test_end_to_end_workflow(self, sample_data):
        """Test complete end-to-end workflow."""
        X, t, y = sample_data

        # Split data
        train_size = int(0.7 * len(X))
        X_train, X_test = X[:train_size], X[train_size:]
        t_train, t_test = t[:train_size], t[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        # Initialize and fit
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            random_seed=DEFAULT_RANDOM_SEED,
            n_estimators=20,
        )
        pipeline.fit(X_train, t_train, y_train)

        # Make predictions
        predictions = pipeline.predict(X_test)
        assert predictions.shape == (len(X_test), 2)

        # Get policies
        policies = pipeline.policy(X_test)
        assert len(policies) == len(X_test)

        # Evaluate
        qini_auc, qini_df = pipeline.evaluate(X_test, t_test, y_test)
        assert isinstance(qini_auc, float)
        assert not qini_df.empty

        # Save and reload
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "integration_test_model.joblib"
            pipeline.save(model_path, "1.0.0")

            loaded_pipeline = UpliftClassifierPipeline.load(model_path)

            # Test loaded model works
            loaded_predictions = loaded_pipeline.predict(X_test)
            pd.testing.assert_frame_equal(predictions, loaded_predictions)

    def test_end_to_end_workflow_t_learner(self, sample_data):
        """Test complete end-to-end workflow with T-learner."""
        X, t, y = sample_data

        # Split data
        train_size = int(0.7 * len(X))
        X_train, X_test = X[:train_size], X[train_size:]
        t_train, t_test = t[:train_size], t[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        # Initialize and fit T-learner
        pipeline = UpliftClassifierPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="T",
            random_seed=DEFAULT_RANDOM_SEED,
            n_estimators=20,
        )
        pipeline.fit(X_train, t_train, y_train)

        # Make predictions
        predictions = pipeline.predict(X_test)
        assert predictions.shape == (len(X_test), 2)

        # Get policies
        policies = pipeline.policy(X_test)
        assert len(policies) == len(X_test)

        # Evaluate
        qini_auc, qini_df = pipeline.evaluate(X_test, t_test, y_test)
        assert isinstance(qini_auc, float)
        assert not qini_df.empty

    def test_with_different_data_types(self):
        """Test pipeline with different data types."""
        # Create data with mixed types
        X = pd.DataFrame(
            {
                "numeric": [1.0, 2.0, 3.0, 4.0],
                "categorical": ["A", "B", "A", "B"],
                "boolean": [True, False, True, False],
                "integer": [1, 2, 3, 4],
            }
        )
        t = pd.Series(["control", "treatment_A", "control", "treatment_A"])
        y = pd.Series([0, 1, 0, 1])  # Binary outcome

        pipeline = UpliftClassifierPipeline(
            "control", "treatment_A", random_seed=DEFAULT_RANDOM_SEED
        )
        pipeline.fit(X, t, y)

        predictions = pipeline.predict(X)
        assert predictions.shape == (len(X), 1)  # Only one treatment vs control

        # Test policy with single treatment
        policies = pipeline.policy(X)
        assert len(policies) == len(X)
        assert set(policies.columns) == {"treatment_A", "max_uplift", "policy"}
        unique_policies = set(policies["policy"])
        assert unique_policies.issubset({"control", "treatment_A"})


class TestSLearnerClassifierCoverageBranches:
    """Cover missing branches in SLearnerClassifier (lines 162, 167, 233)."""

    @pytest.fixture
    def fitted_slearner(self):
        from lightgbm import LGBMClassifier

        rng = np.random.default_rng(0)
        n = 80
        X = rng.normal(size=(n, 3))
        treatment = np.array(["control"] * 40 + ["T1"] * 40)
        target = rng.integers(0, 2, n)

        model = SLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        model.fit(X, treatment, target)
        return model, X

    def test_get_shap_values_list_branch(self, fitted_slearner, monkeypatch):
        """Lines 162, 167: shap_values() returns a list — take index [1]."""
        model, X = fitted_slearner

        # Simulate old-style SHAP returning a list of arrays per class
        n, nf1 = X.shape[0], X.shape[1] + 1  # +1 for treatment indicator column
        fake_array = np.zeros((n, nf1))

        import shap

        monkeypatch.setattr(
            shap.TreeExplainer,
            "shap_values",
            lambda self, arr: [fake_array, fake_array],
        )

        result = model.get_shap_values(X)
        assert "T1" in result
        # Result should be differences of feature columns only (no treatment indicator)
        assert result["T1"].shape == (n, X.shape[1])

    def test_plot_shap_values_show_true_calls_plt_show(self, fitted_slearner, monkeypatch):
        """Line 233: plt.show() is called when show=True."""
        model, X = fitted_slearner
        show_called = []
        monkeypatch.setattr(plt, "show", lambda: show_called.append(True))
        # Suppress the beeswarm rendering
        import shap

        monkeypatch.setattr(shap.plots, "beeswarm", lambda *a, **kw: None)

        shap_dict = {"T1": np.zeros((X.shape[0], X.shape[1]))}
        model.plot_shap_values(X, shap_dict=shap_dict, show=True)
        assert len(show_called) == 1

    def test_plot_shap_values_show_false_skips_plt_show(self, fitted_slearner, monkeypatch):
        """Confirm show=False does NOT call plt.show() (guard for line 233 branch)."""
        model, X = fitted_slearner
        show_called = []
        monkeypatch.setattr(plt, "show", lambda: show_called.append(True))
        import shap

        monkeypatch.setattr(shap.plots, "beeswarm", lambda *a, **kw: None)

        shap_dict = {"T1": np.zeros((X.shape[0], X.shape[1]))}
        model.plot_shap_values(X, shap_dict=shap_dict, show=False)
        assert len(show_called) == 0


class TestTLearnerClassifierCoverageBranches:
    """Cover missing branches in TLearnerClassifier (lines 79, 101, 211, 217, 281)."""

    def test_t_groups_property_raises_when_unfitted(self):
        """Line 79: t_groups property raises ModelNotFittedError before fit()."""
        from lightgbm import LGBMClassifier

        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier())
        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            _ = model.t_groups

    def test_resolve_treatment_learner_dict_fallback_to_learner(self):
        """Line 101: dict treatment_learners missing key falls back to _learner."""
        from lightgbm import LGBMClassifier

        rng = np.random.default_rng(1)
        n = 80
        X = rng.normal(size=(n, 3))
        # Two treatment groups; only T1 has an explicit learner in the dict
        treatment = np.array(["control"] * 27 + ["T1"] * 27 + ["T2"] * 26)
        target = rng.integers(0, 2, n)

        model = TLearnerClassifier(
            control_name="control",
            learner=LGBMClassifier(n_estimators=5),
            treatment_learners={"T1": LGBMClassifier(n_estimators=3)},
        )
        model.fit(X, treatment, target)
        # T2 falls back to _learner — fit should succeed
        assert "T2" in model.models_t

    @pytest.fixture
    def fitted_tlearner(self):
        from lightgbm import LGBMClassifier

        rng = np.random.default_rng(2)
        n = 80
        X = rng.normal(size=(n, 3))
        treatment = np.array(["control"] * 40 + ["T1"] * 40)
        target = rng.integers(0, 2, n)

        model = TLearnerClassifier(control_name="control", learner=LGBMClassifier(n_estimators=5))
        model.fit(X, treatment, target)
        return model, X

    def test_get_shap_values_list_branch(self, fitted_tlearner, monkeypatch):
        """Lines 211, 217: shap_values() returns a list — take index [1]."""
        model, X = fitted_tlearner
        n = X.shape[0]
        fake_array = np.zeros((n, X.shape[1]))

        import shap

        monkeypatch.setattr(
            shap.TreeExplainer,
            "shap_values",
            lambda self, arr: [fake_array, fake_array],
        )

        result = model.get_shap_values(X)
        assert "T1" in result
        assert result["T1"].shape == (n, X.shape[1])

    def test_plot_shap_values_show_true_calls_plt_show(self, fitted_tlearner, monkeypatch):
        """Line 281: plt.show() is called when show=True."""
        model, X = fitted_tlearner
        show_called = []
        monkeypatch.setattr(plt, "show", lambda: show_called.append(True))
        import shap

        monkeypatch.setattr(shap.plots, "beeswarm", lambda *a, **kw: None)

        shap_dict = {"T1": np.zeros((X.shape[0], X.shape[1]))}
        model.plot_shap_values(X, shap_dict=shap_dict, show=True)
        assert len(show_called) == 1


class TestSampleWeight:
    """Tests for sample_weight support in classifier meta-learners and pipelines."""

    @pytest.fixture
    def clf_data(self):
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n = 300
        X = rng.normal(size=(n, 3))
        t = rng.choice(["control", "T1", "T2"], n)
        base = 1 / (1 + np.exp(-X[:, 0]))
        effect = np.where(t == "T1", 0.15, np.where(t == "T2", 0.1, 0.0))
        y = (rng.random(n) < np.clip(base + effect, 0, 1)).astype(int)
        return X, t, y

    @pytest.mark.parametrize("model_cls", [SLearnerClassifier, TLearnerClassifier])
    def test_meta_fit_with_sample_weight_matches_replicated_rows(self, model_cls, clf_data):
        """Weighted fit matches fitting on rows repeated by integer weights."""
        X, t, y = clf_data
        weights = np.random.default_rng(0).integers(1, 4, size=X.shape[0])
        kwargs = {"control_name": "control", "learner": LogisticRegression(max_iter=1000)}

        weighted = model_cls(**kwargs).fit(X, t, y, sample_weight=weights)
        repeated = model_cls(**kwargs).fit(
            np.repeat(X, weights, axis=0),
            np.repeat(t, weights),
            np.repeat(y, weights),
        )

        assert np.allclose(weighted.predict(X), repeated.predict(X), atol=1e-6)

    @pytest.mark.parametrize("model_cls", [SLearnerClassifier, TLearnerClassifier])
    def test_meta_fit_invalid_sample_weight_raises(self, model_cls, clf_data):
        """Invalid sample_weight raises ValueError."""
        X, t, y = clf_data
        model = model_cls(control_name="control", learner=LogisticRegression(max_iter=1000))
        for sample_weight, match in (
            (np.ones(10), "length"),
            (np.full(len(y), -1.0), "non-negative"),
            (np.ones((len(y), 1)), "1-D"),
        ):
            with pytest.raises(ValueError, match=match):
                model.fit(X, t, y, sample_weight=sample_weight)

    def test_pipeline_fit_with_sample_weight_s_and_t(self, sample_data):
        """sample_weight reaches the meta-learner and changes the fit."""
        X, t, y = sample_data
        weights = pd.Series(np.where(X["feature1"] > 0, 50.0, 1.0), index=X.index)
        for model_type in ("S", "T"):
            base = UpliftClassifierPipeline(
                "control",
                "treatment_A",
                "treatment_B",
                model_type=model_type,
                random_seed=DEFAULT_RANDOM_SEED,
                n_estimators=10,
            ).fit(X, t, y)
            weighted = UpliftClassifierPipeline(
                "control",
                "treatment_A",
                "treatment_B",
                model_type=model_type,
                random_seed=DEFAULT_RANDOM_SEED,
                n_estimators=10,
            ).fit(X, t, y, sample_weight=weights)

            base_pred = base.predict(X).to_numpy()
            weighted_pred = weighted.predict(X).to_numpy()
            assert weighted_pred.shape == (X.shape[0], 2)
            assert np.isfinite(weighted_pred).all()
            assert not np.allclose(base_pred, weighted_pred)

    def test_pipeline_fit_invalid_sample_weight_raises(self, sample_data):
        """Invalid sample_weight raises ValueError from the pipeline."""
        X, t, y = sample_data
        pipeline = UpliftClassifierPipeline("control", "treatment_A", "treatment_B")
        with pytest.raises(ValueError, match="length"):
            pipeline.fit(X, t, y, sample_weight=np.ones(10))
