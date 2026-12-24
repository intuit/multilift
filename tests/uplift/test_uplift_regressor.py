import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from multilift.exceptions import ModelNotFittedError
from multilift.preproc import OneHotPreprocessor
from multilift.uplift.regressor import UpliftRegressorPipeline

# Test constants
DEFAULT_RANDOM_SEED = 42
TREATMENT_2_VALUE = 2
TREATMENT_3_VALUE = 3
TEST_SUBSET_SIZE = 10
N_TREATMENT_GROUPS = 2


@pytest.fixture(scope="module")
def sample_data():
    """Create sample data for testing."""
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

    # Outcomes - make treatment effect visible
    base_outcome = X["feature1"] + 0.5 * X["feature2"] + rng.normal(0, 0.1, n_samples)
    treatment_effect1 = np.where(t == 1, 0.2, 0)  # positive effect for treatment 1
    treatment_effect2 = np.where(t == TREATMENT_2_VALUE, 0.3, 0)  # positive effect for treatment 2
    y = pd.Series(base_outcome + treatment_effect1 + treatment_effect2)

    # Map treatments to names
    t_named = t.map({0: "control", 1: "treatment_A", 2: "treatment_B"})

    return X, t_named, y


@pytest.fixture(scope="module")
def sample_data_three_treatments():
    """Create sample data with three treatments for testing."""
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

    # Outcomes - make treatment effect visible
    base_outcome = X["feature1"] + 0.5 * X["feature2"] + rng.normal(0, 0.1, n_samples)
    treatment_effect1 = np.where(t == 1, 0.2, 0)
    treatment_effect2 = np.where(t == TREATMENT_2_VALUE, 0.3, 0)
    treatment_effect3 = np.where(t == TREATMENT_3_VALUE, 0.4, 0)
    y = pd.Series(base_outcome + treatment_effect1 + treatment_effect2 + treatment_effect3)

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
    pipeline = UpliftRegressorPipeline(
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
    pipeline = UpliftRegressorPipeline(
        "control",
        "treatment_A",
        "treatment_B",
        model_type="T",
        random_seed=DEFAULT_RANDOM_SEED,
        n_estimators=10,  # Small for faster tests
    )
    pipeline.fit(X, t, y)
    return pipeline


class TestUpliftRegressorPipeline:
    """Test suite for UpliftRegressorPipeline."""

    def test_init_basic(self):
        """Test basic initialization."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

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
        pipeline = UpliftRegressorPipeline(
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
        UpliftRegressorPipeline(
            "control", "treatment_A", random_state=999, random_seed=DEFAULT_RANDOM_SEED
        )

        # Check that warning was logged
        assert "Random seed is set in model_params" in caplog.text

    def test_init_model_type_t(self):
        """Test initialization with T-learner model type."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B", model_type="T")
        assert pipeline._model_type == "T"

    def test_init_model_type_default(self):
        """Test that default model type is S."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A")
        assert pipeline._model_type == "S"

    def test_init_with_preprocessor(self, sample_data):
        """Test initialization with a pre-fitted preprocessor."""
        X, _, _ = sample_data
        preprocessor = OneHotPreprocessor()
        preprocessor.fit(X)

        pipeline = UpliftRegressorPipeline("control", "treatment_A", preprocessor=preprocessor)

        assert pipeline._preprocessor is preprocessor
        assert pipeline._preprocessor.is_fitted

    def test_repr(self):
        """Test string representation."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B")
        repr_str = repr(pipeline)

        assert "UpliftRegressorPipeline" in repr_str
        assert "control" in repr_str
        assert "treatment_A" in repr_str
        assert "treatment_B" in repr_str

    def test_properties_before_fitting(self):
        """Test properties before fitting."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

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

    def test_get_feature_names_not_fitted(self):
        """Test get_feature_names raises error when preprocessor is not initialized."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

        with pytest.raises(RuntimeError, match="Preprocess is not initialized"):
            pipeline.get_feature_names()

    def test_preprocess_training(self, sample_data):
        """Test preprocessing during training."""
        X, _, _ = sample_data
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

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

        pipeline = UpliftRegressorPipeline(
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

        pipeline = UpliftRegressorPipeline("control", "treatment_A", preprocessor=preprocessor)

        # Should use the pre-fitted preprocessor without refitting
        X_processed = pipeline.preprocess(X, training=True)
        assert isinstance(X_processed, pd.DataFrame)
        assert X_processed.shape[0] == X.shape[0]

    def test_fit(self, sample_data):
        """Test fit method."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
            "control", "treatment_A", "treatment_B", random_seed=DEFAULT_RANDOM_SEED
        )

        result = pipeline.fit(X, t, y)

        # Should return self
        assert result is pipeline
        assert pipeline._model is not None
        assert pipeline._preprocessor is not None

    def test_fit_t_learner(self, sample_data):
        """Test fit method with T-learner."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
            "control", "treatment_A", "treatment_B", model_type="T", random_seed=DEFAULT_RANDOM_SEED
        )

        result = pipeline.fit(X, t, y)

        # Should return self
        assert result is pipeline
        assert pipeline._model is not None
        assert pipeline._preprocessor is not None
        # Check it's actually a T-learner
        from multilift.uplift.meta import TLearnerRegressor

        assert isinstance(pipeline._model, TLearnerRegressor)

    def test_fit_t_learner_separate_params(self, sample_data):
        """Test fit method with T-learner with separate learner parameters."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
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
        from multilift.uplift.meta import TLearnerRegressor

        assert isinstance(pipeline._model, TLearnerRegressor)

    def test_fit_t_learner_per_treatment_params(self, sample_data):
        """Test fit method with T-learner with per-treatment learner parameters."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="T",
            random_seed=DEFAULT_RANDOM_SEED,
            control_learner_params={"n_estimators": 50, "learning_rate": 0.05},
            treatment_learner_params={
                "treatment_A": {"n_estimators": 80, "learning_rate": 0.1},
                "treatment_B": {"n_estimators": 120, "learning_rate": 0.05},
            },
        )

        result = pipeline.fit(X, t, y)

        assert result is pipeline
        assert pipeline._model is not None

        from multilift.uplift.meta import TLearnerRegressor

        assert isinstance(pipeline._model, TLearnerRegressor)

        # Verify per-treatment learners were created
        model = pipeline._model
        assert len(model.models_t) == N_TREATMENT_GROUPS
        assert "treatment_A" in model.models_t
        assert "treatment_B" in model.models_t

        # Verify predictions work
        predictions = pipeline.predict(X)
        assert predictions.shape == (X.shape[0], N_TREATMENT_GROUPS)
        assert np.isfinite(predictions.values).all()

    def test_fit_x_learner_not_implemented(self, sample_data):
        """Test that X-learner raises NotImplementedError."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
            "control", "treatment_A", "treatment_B", model_type="X", random_seed=DEFAULT_RANDOM_SEED
        )

        with pytest.raises(NotImplementedError, match="X-Learner is not implemented yet"):
            pipeline.fit(X, t, y)

    def test_fit_invalid_model_type(self, sample_data):
        """Test that invalid model_type raises ValueError."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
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
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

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
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.policy(X)

    def test_policy_with_three_treatments(self, sample_data_three_treatments):
        """Test that policy works correctly with three treatments."""
        X, t, y = sample_data_three_treatments
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B", "treatment_C")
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
        base_outcome = X["feature1"] + 0.5 * X["feature2"] + rng.normal(0, 0.1, n_samples)
        treatment_effect = np.where(t == "treatment_A", 0.2, 0)
        y = pd.Series(base_outcome + treatment_effect)

        # Create pipeline with only 1 treatment
        pipeline = UpliftRegressorPipeline(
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
        base_outcome = X["feature1"] + 0.5 * X["feature2"] + rng.normal(0, 0.1, n_samples)
        treatment_effect = np.where(t == "treatment_A", 0.2, 0)
        y = pd.Series(base_outcome + treatment_effect)

        pipeline = UpliftRegressorPipeline(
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
        base_outcome = X["feature1"] + 0.5 * X["feature2"] + rng.normal(0, 0.1, n_samples)
        treatment_effect = np.where(t == "treatment_A", 0.2, 0)
        y = pd.Series(base_outcome + treatment_effect)

        pipeline = UpliftRegressorPipeline(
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

    def test_policy_single(self, fitted_pipeline, sample_data):
        """Test policy_single method."""
        X, _, _ = sample_data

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

        result_default = fitted_pipeline.policy_single(X, treatment_idx=0)
        result_with_threshold = fitted_pipeline.policy_single(X, treatment_idx=0, threshold=0.1)

        # Higher threshold should result in more control recommendations
        control_count_default = (result_default["policy"] == "control").sum()
        control_count_threshold = (result_with_threshold["policy"] == "control").sum()
        assert control_count_threshold >= control_count_default

    def test_policy_single_invalid_treatment_idx(self, fitted_pipeline, sample_data):
        """Test policy_single raises error for invalid treatment_idx."""
        X, _, _ = sample_data

        with pytest.raises(IndexError, match="Invalid treatment indices"):
            fitted_pipeline.policy_single(X, treatment_idx=5)

    def test_policy_single_negative_threshold(self, fitted_pipeline, sample_data):
        """Test policy_single raises error for negative threshold."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="Threshold must be non-negative"):
            fitted_pipeline.policy_single(X, treatment_idx=0, threshold=-0.1)

    def test_policy_per_recipe_threshold(self, fitted_pipeline, sample_data):
        """Test policy with per-recipe dict thresholds."""
        X, _, _ = sample_data

        tau_df = fitted_pipeline.predict(X)
        tau_a_max = tau_df["treatment_A"].max()
        tau_b_max = tau_df["treatment_B"].max()

        # Set cutoff so high that neither treatment qualifies → all control
        high_cutoffs = {
            "treatment_A": float(tau_a_max + 1),
            "treatment_B": float(tau_b_max + 1),
        }
        result = fitted_pipeline.policy(X, threshold=high_cutoffs)

        assert (result["policy"] == "control").all()

    def test_policy_per_recipe_threshold_decision_logic(self, fitted_pipeline, sample_data):
        """Test that per-recipe threshold masks treatments independently."""
        X, _, _ = sample_data

        tau_df = fitted_pipeline.predict(X)
        tau = tau_df.to_numpy(dtype=np.float32)

        # Use median of each treatment as cutoff so roughly half pass each
        cutoff_a = float(np.median(tau[:, 0]))
        cutoff_b = float(np.median(tau[:, 1]))
        cutoffs = {"treatment_A": cutoff_a, "treatment_B": cutoff_b}

        result = fitted_pipeline.policy(X, threshold=cutoffs)

        for idx in range(len(result)):
            row = result.iloc[idx]
            a_eligible = row["treatment_A"] >= cutoff_a
            b_eligible = row["treatment_B"] >= cutoff_b
            policy = row["policy"]

            if not a_eligible and not b_eligible:
                assert policy == "control", f"Row {idx}: expected control"
            elif a_eligible and not b_eligible:
                assert policy == "treatment_A", f"Row {idx}: expected treatment_A"
            elif not a_eligible and b_eligible:
                assert policy == "treatment_B", f"Row {idx}: expected treatment_B"
            else:
                # Both eligible → highest score wins
                expected = (
                    "treatment_A" if row["treatment_A"] >= row["treatment_B"] else "treatment_B"
                )
                assert policy == expected, f"Row {idx}: expected {expected}"

    def test_policy_per_recipe_threshold_partial_keys(self, fitted_pipeline, sample_data):
        """Test that missing recipe keys default to 0 cutoff."""
        X, _, _ = sample_data

        # Only set cutoff for treatment_A; treatment_B defaults to 0
        result = fitted_pipeline.policy(X, threshold={"treatment_A": 999.0})

        # treatment_A should never be assigned (cutoff impossibly high)
        assert "treatment_A" not in result["policy"].values

        # Every row should be either treatment_B or control
        valid_policies = {"treatment_B", "control"}
        assert set(result["policy"].unique()).issubset(valid_policies)

    def test_policy_per_recipe_threshold_unknown_key_raises(self, fitted_pipeline, sample_data):
        """Test that unknown recipe names in threshold dict raise ValueError."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="Unknown recipe names"):
            fitted_pipeline.policy(X, threshold={"nonexistent_recipe": 5.0})

    def test_policy_per_recipe_threshold_negative_value_raises(self, fitted_pipeline, sample_data):
        """Test that negative values in threshold dict raise ValueError."""
        X, _, _ = sample_data

        with pytest.raises(ValueError, match="non-negative"):
            fitted_pipeline.policy(X, threshold={"treatment_A": -1.0})

    def test_policy_subset_per_recipe_threshold(self, fitted_pipeline, sample_data):
        """Test policy_subset with per-recipe dict thresholds."""
        X, _, _ = sample_data

        tau_df = fitted_pipeline.predict(X, treatment_indices=[0, 1])
        tau_a_max = tau_df["treatment_A"].max()

        cutoffs = {"treatment_A": float(tau_a_max + 1), "treatment_B": 0.0}
        result = fitted_pipeline.policy_subset(X, treatment_indices=[0, 1], threshold=cutoffs)

        # treatment_A should never be assigned
        assert "treatment_A" not in result["policy"].values

    def test_evaluate_unfitted_raises_error(self, sample_data):
        """Test that evaluate raises error when model is not fitted."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B")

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
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B")

        with pytest.raises(ModelNotFittedError, match="Model is not fitted"):
            pipeline.plot(X, t, y)

    @patch("multilift.uplift.regressor.UpliftExploreEvaluator")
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

    def test_shap(self, fitted_pipeline, sample_data):
        """Test that SHAP method returns SHAP values."""
        X, _, _ = sample_data

        shap_values = fitted_pipeline.shap(X)

        # Should return a dictionary
        assert isinstance(shap_values, dict)
        # Should have keys for each treatment
        assert len(shap_values) > 0

    def test_save_unfitted_raises_error(self, sample_data):
        """Test that save raises error when model is not fitted."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B")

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
            loaded_pipeline = UpliftRegressorPipeline.load(saved_path)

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
            UpliftRegressorPipeline.load("nonexistent_model.joblib")

    def test_load_corrupted_file(self):
        """Test loading from corrupted file."""
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as temp_file:
            # Write invalid data
            temp_file.write(b"corrupted data")
            temp_file.flush()

            with pytest.raises(ValueError, match="Failed to load model"):
                UpliftRegressorPipeline.load(temp_file.name)

    def test_property_setters(self):
        """Test property setters."""
        pipeline = UpliftRegressorPipeline("control", "treatment_A")

        mock_preprocessor = OneHotPreprocessor()
        from lightgbm import LGBMRegressor

        from multilift.uplift.meta import SLearnerRegressor, TLearnerRegressor

        mock_s_model = SLearnerRegressor(control_name="control", learner=LGBMRegressor())
        mock_t_model = TLearnerRegressor(control_name="control", learner=LGBMRegressor())

        pipeline.preprocessor = mock_preprocessor
        pipeline.model = mock_s_model

        assert pipeline.preprocessor is mock_preprocessor
        assert pipeline.model is mock_s_model

        pipeline.model = mock_t_model
        assert pipeline.model is mock_t_model


class TestUpliftRegressorPipelineIntegration:
    """Integration tests for UpliftRegressorPipeline."""

    def test_end_to_end_workflow(self, sample_data):
        """Test complete end-to-end workflow."""
        X, t, y = sample_data

        # Split data
        train_size = int(0.7 * len(X))
        X_train, X_test = X[:train_size], X[train_size:]
        t_train, t_test = t[:train_size], t[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        # Initialize and fit
        pipeline = UpliftRegressorPipeline(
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

            loaded_pipeline = UpliftRegressorPipeline.load(model_path)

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
        pipeline = UpliftRegressorPipeline(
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
        y = pd.Series([0.1, 0.2, 0.15, 0.25])

        pipeline = UpliftRegressorPipeline(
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


class TestRegressorCoverageBranches:
    """Targeted tests for missing branches in regressor.py and _tlearner.py."""

    # ------------------------------------------------------------------
    # regressor.py line 152: nested list __init__ guard
    # ------------------------------------------------------------------

    def test_init_nested_list_treatment_names_raises(self):
        """Line 152: passing a list as a treatment name raises TypeError."""
        with pytest.raises(TypeError, match="Treatment_names should not be nested lists"):
            UpliftRegressorPipeline("control", ["treatment_A"])

    # ------------------------------------------------------------------
    # regressor.py line 217: T-learner with shared treatment params
    # ------------------------------------------------------------------

    def test_fit_t_learner_shared_treatment_params(self, sample_data):
        """Line 217: T-learner with control_learner_params + flat treatment_learner_params."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline(
            "control",
            "treatment_A",
            "treatment_B",
            model_type="T",
            random_seed=DEFAULT_RANDOM_SEED,
            control_learner_params={"n_estimators": 5},
            treatment_learner_params={"n_estimators": 8},  # flat dict → shared treatment learner
        )
        pipeline.fit(X, t, y)

        from multilift.uplift.meta import TLearnerRegressor

        assert isinstance(pipeline._model, TLearnerRegressor)
        predictions = pipeline.predict(X)
        assert predictions.shape == (X.shape[0], N_TREATMENT_GROUPS)

    # ------------------------------------------------------------------
    # regressor.py line 404: mutually exclusive treatment_idx + treatment_indices
    # ------------------------------------------------------------------

    def test_predict_mutual_exclusion_raises(self, fitted_pipeline, sample_data):
        """Line 404: both treatment_idx and treatment_indices raises ValueError."""
        X, _, _ = sample_data
        with pytest.raises(ValueError, match="Only one of treatment_idx or treatment_indices"):
            fitted_pipeline.predict(X, treatment_idx=0, treatment_indices=[0])

    # ------------------------------------------------------------------
    # regressor.py line 470: empty treatment_indices in policy_subset
    # ------------------------------------------------------------------

    def test_policy_subset_empty_raises(self, fitted_pipeline, sample_data):
        """Line 470: policy_subset with empty treatment_indices raises ValueError."""
        X, _, _ = sample_data
        with pytest.raises(ValueError, match="treatment_indices cannot be empty"):
            fitted_pipeline.policy_subset(X, treatment_indices=[])

    # ------------------------------------------------------------------
    # regressor.py line 540 + 543: recipe_names length mismatch in policy_subset
    # ------------------------------------------------------------------

    def test_policy_subset_recipe_names_mismatch_raises(self, fitted_pipeline, sample_data):
        """Lines 540, 543: recipe_names length != treatment_indices length raises."""
        X, _, _ = sample_data
        with pytest.raises(ValueError, match="recipe_names length"):
            fitted_pipeline.policy_subset(X, treatment_indices=[0, 1], recipe_names=["only_one"])

    # ------------------------------------------------------------------
    # regressor.py lines 679-692: plot() with a subset of treatment_names
    # ------------------------------------------------------------------

    def test_plot_with_treatment_names_subset(self, fitted_pipeline, sample_data):
        """Lines 679-692: plot() filters to a named treatment subset."""
        X, t, y = sample_data
        with patch("multilift.uplift.regressor.UpliftExploreEvaluator") as mock_cls:
            mock_axes = plt.figure().add_subplot(111)
            mock_cls.return_value.plot_binned_actual_uplift.return_value = mock_axes

            result = fitted_pipeline.plot(X, t, y, treatment_names=["treatment_A"])

        assert result is mock_axes
        # Evaluator should be constructed with only the subset treatment
        mock_cls.assert_called_once_with("control", "treatment_A")

    def test_plot_invalid_treatment_names_raises(self, fitted_pipeline, sample_data):
        """Line 679: treatment_names not a subset raises ValueError."""
        X, t, y = sample_data
        with pytest.raises(ValueError, match="treatment_names must be a subset"):
            fitted_pipeline.plot(X, t, y, treatment_names=["nonexistent"])

    # ------------------------------------------------------------------
    # regressor.py lines 726-728: plot_uplift_bins
    # ------------------------------------------------------------------

    def test_plot_uplift_bins(self, fitted_pipeline, sample_data):
        """Lines 726-728: plot_uplift_bins delegates to standalone function."""
        X, t, y = sample_data
        with patch("multilift.uplift.regressor.plot_uplift_bins") as mock_fn:
            mock_axes = plt.figure().add_subplot(111)
            mock_fn.return_value = mock_axes

            result = fitted_pipeline.plot_uplift_bins(X, t, y)

        assert result is mock_axes
        mock_fn.assert_called_once()

    # ------------------------------------------------------------------
    # regressor.py line 883: nested list treatment_names in load()
    # ------------------------------------------------------------------

    def test_load_nested_list_treatment_names(self, fitted_pipeline, sample_data, tmp_path):
        """Line 883: load() handles legacy nested-list treatment_names."""
        import joblib

        X, _, _ = sample_data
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
            "class_name": "UpliftRegressorPipeline",
        }
        filepath = tmp_path / "legacy_model.joblib"
        joblib.dump(state, filepath)

        loaded = UpliftRegressorPipeline.load(filepath)
        assert loaded._treatment_names == ["treatment_A", "treatment_B"]
        predictions = loaded.predict(X)
        assert predictions.shape == (X.shape[0], 2)


class TestTLearnerRegressorCoverageBranches:
    """Cover missing branches in _tlearner.py (lines 294-295, 313-315)."""

    @pytest.fixture
    def fitted_tlearner(self):
        from lightgbm import LGBMRegressor

        from multilift.uplift.meta import TLearnerRegressor

        rng = np.random.default_rng(3)
        n = 80
        X = rng.normal(size=(n, 3))
        treatment = np.array(["control"] * 40 + ["T1"] * 40)
        target = rng.normal(size=n)

        model = TLearnerRegressor(control_name="control", learner=LGBMRegressor(n_estimators=5))
        model.fit(X, treatment, target)
        return model, X

    def test_plot_shap_values_with_save_dir(self, fitted_tlearner, monkeypatch, tmp_path):
        """Lines 294-295: save_dir branch saves PNG files."""
        model, X = fitted_tlearner
        import shap

        monkeypatch.setattr(shap.plots, "beeswarm", lambda *a, **kw: None)
        monkeypatch.setattr(plt, "savefig", lambda path, **kw: None)
        monkeypatch.setattr(plt, "show", lambda: None)

        shap_dict = {"T1": np.zeros((X.shape[0], X.shape[1]))}
        # Should not raise; exercises the save_dir mkdir + savefig path
        model.plot_shap_values(X, shap_dict=shap_dict, show=False, save_dir=str(tmp_path))

    def test_plot_shap_values_show_true(self, fitted_tlearner, monkeypatch):
        """Lines 313-315: plt.show() is called when show=True."""
        model, X = fitted_tlearner
        show_called = []
        import shap

        monkeypatch.setattr(shap.plots, "beeswarm", lambda *a, **kw: None)
        monkeypatch.setattr(plt, "show", lambda: show_called.append(True))

        shap_dict = {"T1": np.zeros((X.shape[0], X.shape[1]))}
        model.plot_shap_values(X, shap_dict=shap_dict, show=True)
        assert len(show_called) == 1


class TestPipelineSampleWeight:
    """Tests for sample_weight forwarding in UpliftRegressorPipeline.fit."""

    def test_fit_with_sample_weight_s_and_t(self, sample_data):
        """sample_weight reaches the meta-learner and changes the fit."""
        X, t, y = sample_data
        weights = np.where(X["feature1"] > 0, 50.0, 1.0)
        for model_type in ("S", "T"):
            base = UpliftRegressorPipeline(
                "control",
                "treatment_A",
                "treatment_B",
                model_type=model_type,
                random_seed=DEFAULT_RANDOM_SEED,
                n_estimators=10,
            ).fit(X, t, y)
            weighted = UpliftRegressorPipeline(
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

    def test_fit_with_pandas_sample_weight(self, sample_data):
        """sample_weight accepts a pandas Series."""
        X, t, y = sample_data
        weights = pd.Series(np.ones(X.shape[0]), index=X.index)
        pipeline = UpliftRegressorPipeline(
            "control", "treatment_A", "treatment_B", random_seed=DEFAULT_RANDOM_SEED
        ).fit(X, t, y, sample_weight=weights)
        assert pipeline.predict(X).shape == (X.shape[0], 2)

    @pytest.mark.parametrize(
        ("sample_weight", "match"),
        [
            (np.ones(10), "length"),
            (np.full(100, -1.0), "non-negative"),
        ],
    )
    def test_fit_invalid_sample_weight_raises(self, sample_data, sample_weight, match):
        """Invalid sample_weight raises ValueError."""
        X, t, y = sample_data
        pipeline = UpliftRegressorPipeline("control", "treatment_A", "treatment_B")
        with pytest.raises(ValueError, match=match):
            pipeline.fit(X, t, y, sample_weight=sample_weight)
