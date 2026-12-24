import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.text import Text

from multilift.datasets import make_uplift_data
from multilift.uplift.eval import (
    UpliftExploitEvaluator,
    UpliftExploreEvaluator,
    compute_best_uplift,
    compute_binned_uplift,
    compute_qini,
    plot_qini_curve,
    plot_uplift_bins,
)
from multilift.uplift.eval.utils import assign_bins

# Test constants
DEFAULT_N_BINS = 10
CUSTOM_N_BINS = 5
EXPECTED_SUBPLOTS = 2
N_FEATURES = 5
DEFAULT_RANDOM_SEED = 42
EXPECTED_ROWS_AFTER_DROP = 3
EXPECTED_ROWS_NO_DROP = 2
EXPECTED_CALIBRATION_ROWS = 4
EXPECTED_VALID_CALIBRATION_ROWS = 4
HIGH_CORR_THRESHOLD = 0.99
# Ground-truth checks: 95% intervals over simulated experiments. Coverage is held to 80%,
# well under the nominal 95% to allow for sampling error over N_TRUTH_RUNS runs, but far
# above what a biased estimator or a wrong standard error would reach.
N_TRUTH_RUNS = 30
N_TRUTH_SAMPLES = 20_000
Z_95 = 1.959963984540054
MIN_COVERAGE = 0.80
MAX_CONFOUNDED_COVERAGE = 0.2


@pytest.fixture(scope="module")
def sample_data():
    """Create sample data for testing."""
    rng = np.random.default_rng(42)
    n_samples = 50

    t = pd.Series(rng.choice(["control", "treatment_A", "treatment_B"], n_samples))
    y = pd.Series(rng.normal(10, 2, n_samples))
    tau = pd.Series(rng.uniform(0, 5, n_samples))
    tau_2d = rng.random((n_samples, 2))

    return t, y, tau, tau_2d


@pytest.fixture(scope="module")
def sample_multi_arm_data():
    """Create sample multi-arm data for UpliftExploreEvaluator testing."""
    rng = np.random.default_rng(42)
    n_samples = 100

    # Treatment assignments: control, treatment_A, treatment_B
    t = pd.Series(rng.choice(["control", "treatment_A", "treatment_B"], n_samples))

    # Outcomes with some treatment effects
    base_outcome = rng.normal(10, 2, n_samples)
    treatment_effect_a = np.where(t == "treatment_A", rng.normal(2, 0.5, n_samples), 0)
    treatment_effect_b = np.where(t == "treatment_B", rng.normal(3, 0.5, n_samples), 0)
    y = pd.Series(base_outcome + treatment_effect_a + treatment_effect_b)

    # Predicted uplift for each treatment vs control
    tau = rng.uniform(-1, 5, (n_samples, 2))

    return t, y, tau


class TestComputeBestUplift:
    """Test compute_best_uplift function."""

    def test_compute_best_uplift(self, sample_data):
        """Test basic functionality."""
        _, _, _, tau_2d = sample_data
        result = compute_best_uplift(tau_2d)

        assert len(result) == len(tau_2d)
        assert all(result >= 0)  # Should be non-negative
        assert all(result <= tau_2d.max(axis=1))  # Should not exceed max


class TestComputeQini:
    """Test compute_qini function."""

    def test_compute_qini(self, sample_data):
        """Test basic functionality."""
        t, y, _, tau_2d = sample_data

        qini_auc, qini_df = compute_qini(tau_2d, t, y, "control", "treatment_A", "treatment_B")

        assert isinstance(qini_auc, float)
        assert isinstance(qini_df, pd.DataFrame)
        assert len(qini_df) == len(t)
        assert all(col in qini_df.columns for col in ["pop_frac", "uplift", "qini"])


class TestPlotUpliftBins:
    """Test plot_uplift_bins function."""

    def test_plot_uplift_bins_basic(self, sample_data):
        """Test basic functionality."""
        t, y, tau, _ = sample_data

        ax = plot_uplift_bins(t, y, tau, "control", "treatment_A", "treatment_B")

        assert isinstance(ax, plt.Axes)
        assert len(ax.patches) == DEFAULT_N_BINS
        plt.close()

    def test_plot_uplift_bins_custom_bins(self, sample_data):
        """Test with custom number of bins."""
        t, y, tau, _ = sample_data

        ax = plot_uplift_bins(t, y, tau, "control", "treatment_A", n_bins=CUSTOM_N_BINS)

        assert len(ax.patches) == CUSTOM_N_BINS
        plt.close()


class TestPlotQiniCurve:
    """Test plot_qini_curve function."""

    def test_plot_qini_curve(self, sample_data):
        """Test basic functionality."""
        t, y, _, tau_2d = sample_data

        _, qini_df = compute_qini(tau_2d, t, y, "control", "treatment_A", "treatment_B")
        axs = plot_qini_curve(qini_df, show=False)

        assert len(axs) == EXPECTED_SUBPLOTS
        plt.close()


class TestUpliftExploreEvaluator:
    """Test UpliftExploreEvaluator class."""

    def test_init_basic(self):
        """Test basic initialization."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        assert evaluator.control_name == "control"
        assert evaluator.treatment_names == ("treatment_A", "treatment_B")
        assert evaluator.n_bins == DEFAULT_N_BINS

    def test_init_custom_bins(self):
        """Test initialization with custom number of bins."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", n_bins=CUSTOM_N_BINS)

        assert evaluator.control_name == "control"
        assert evaluator.treatment_names == ("treatment_A",)
        assert evaluator.n_bins == CUSTOM_N_BINS

    def test_get_recommended_treatment(self, sample_multi_arm_data):
        """Test get_recommended_treatment method."""
        _, _, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        recommendations = evaluator.get_recommended_treatment(tau)

        assert isinstance(recommendations, pd.Series)
        assert len(recommendations) == len(tau)
        assert all(rec in ["treatment_A", "treatment_B"] for rec in recommendations)

    def test_compute_uplift(self, sample_multi_arm_data):
        """Test compute_uplift method."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        result_df = evaluator.compute_uplift(t, y, tau)

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == len(t)

        # Check expected columns exist
        expected_cols = [
            "t",
            "y",
            "tau_0",
            "tau_1",
            "tau_best",
            "bin",
            "recommended_treatment",
            "tau_actual",
        ]
        assert all(col in result_df.columns for col in expected_cols)

        # Check data types and ranges
        assert result_df["bin"].min() >= 1
        assert result_df["bin"].max() <= DEFAULT_N_BINS
        assert all(result_df["tau_best"] >= 0)  # Should be non-negative

    def test_compute_uplift_with_dataframe_tau(self, sample_multi_arm_data):
        """Test compute_uplift method with DataFrame tau input."""
        t, y, tau = sample_multi_arm_data
        tau_df = pd.DataFrame(tau, columns=["tau_A", "tau_B"])
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        result_df = evaluator.compute_uplift(t, y, tau_df)

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == len(t)

    def test_compute_binned_uplift(self, sample_data):
        """Test compute_binned_uplift method."""
        t, y, tau, _ = sample_data

        result_df, bins = compute_binned_uplift(t, y, tau)

        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) <= DEFAULT_N_BINS  # May be fewer if some bins are empty
        assert result_df.index.name == "bin"
        assert isinstance(bins, pd.Series)

    def test_plot(self, sample_multi_arm_data):
        """Test plot method."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        ax = evaluator.plot_binned_uplift(t, y, tau, show=False, save=False)

        assert isinstance(ax, plt.Axes)
        assert ax.get_title() == "Actual Uplift by Bins"
        assert "Binned Score (model's uplift predictions ranked high → low)" in ax.get_xlabel()
        assert "Actual Uplift Per User" in ax.get_ylabel()

        plt.close()

    def test_plot_custom_title(self, sample_multi_arm_data):
        """Test plot method with custom title."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")
        custom_title = "Custom Test Title"

        ax = evaluator.plot_binned_uplift(t, y, tau, title=custom_title, show=False, save=False)

        assert ax.get_title() == custom_title
        plt.close()

    def test_plot_treatment_by_name(self, sample_multi_arm_data):
        """Test plot_treatment method using treatment name."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        ax = evaluator.plot_treatment(
            t, y, tau, treatment_name="treatment_A", show=False, save=False
        )

        assert isinstance(ax, plt.Axes)
        assert "treatment_A" in ax.get_title()
        assert "Binned Score (model's uplift predictions ranked high → low)" in ax.get_xlabel()
        assert "Actual Uplift Per User" in ax.get_ylabel()
        plt.close()

    def test_plot_treatment_by_index(self, sample_multi_arm_data):
        """Test plot_treatment method using treatment index."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        ax = evaluator.plot_treatment(t, y, tau, treatment_idx=1, show=False, save=False)

        assert isinstance(ax, plt.Axes)
        assert "treatment_B" in ax.get_title()
        plt.close()

    def test_plot_treatment_no_parameters_raises_error(self, sample_multi_arm_data):
        """Test plot_treatment method raises error when neither name nor index provided."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        with pytest.raises(
            ValueError, match="Either treatment_name or treatment_idx must be provided"
        ):
            evaluator.plot_treatment(t, y, tau, show=False, save=False)

    def test_plot_treatment_invalid_name_raises_error(self, sample_multi_arm_data):
        """Test plot_treatment method raises error with invalid treatment name."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        with pytest.raises(ValueError, match="not in tuple"):
            evaluator.plot_treatment(
                t, y, tau, treatment_name="invalid_treatment", show=False, save=False
            )

    def test_plot_treatment_invalid_index_raises_error(self, sample_multi_arm_data):
        """Test plot_treatment method raises error with invalid treatment index."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        with pytest.raises(IndexError):
            evaluator.plot_treatment(t, y, tau, treatment_idx=5, show=False, save=False)

    def test_plot_treatment_with_both_name_and_index(self, sample_multi_arm_data):
        """Test plot_treatment method when both name and index are provided."""
        t, y, tau = sample_multi_arm_data
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B")

        # Should use the provided treatment_name and ignore treatment_idx
        ax = evaluator.plot_treatment(
            t, y, tau, treatment_name="treatment_A", treatment_idx=1, show=False, save=False
        )

        assert isinstance(ax, plt.Axes)
        assert "treatment_A" in ax.get_title()
        plt.close()


# ---------------------------------------------------------------------------
# New plotting / comparison / diagnostic methods
# ---------------------------------------------------------------------------


@pytest.fixture
def evaluator():
    """Shared evaluator with 2 treatments."""
    return UpliftExploreEvaluator("control", "treatment_A", "treatment_B")


@pytest.fixture
def multi_arm(evaluator):
    """Larger dataset used by comparison / diagnostic tests."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    n = 200

    t = pd.Series(rng.choice(["control", "treatment_A", "treatment_B"], n))
    base = rng.normal(10, 2, n)
    effect_a = np.where(t == "treatment_A", rng.normal(2, 0.5, n), 0)
    effect_b = np.where(t == "treatment_B", rng.normal(3, 0.5, n), 0)
    y = pd.Series(base + effect_a + effect_b)

    tau = rng.uniform(-1, 5, (n, 2)).astype(np.float32)
    tau2 = rng.uniform(-1, 5, (n, 2)).astype(np.float32)

    X = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "revenue": rng.normal(100, 30, n),
            "segment": rng.choice(["A", "B", "C"], n),
        }
    )

    return t, y, tau, tau2, X


class TestPlotShowSave:
    """Tests for show/save/path parameters on plot methods."""

    def test_plot_predicted_uplift_save(self, multi_arm, evaluator, tmp_path):
        """plot_predicted_uplift respects save/path parameters."""
        _, _, tau, _, _ = multi_arm
        out = tmp_path / "pred.png"
        evaluator.plot_predicted_uplift(tau, show=False, save=True, path=str(out))
        plt.close("all")
        assert out.exists()

    def test_plot_binned_treatment_mix_save(self, multi_arm, evaluator, tmp_path):
        """plot_binned_treatment_mix respects save/path parameters."""
        _, _, tau, _, _ = multi_arm
        out = tmp_path / "mix.png"
        evaluator.plot_binned_treatment_mix(tau, show=False, save=True, path=str(out))
        plt.close("all")
        assert out.exists()

    def test_plot_uplift_distribution_save(self, multi_arm, evaluator, tmp_path):
        """plot_uplift_distribution respects save/path parameters."""
        _, _, tau, _, _ = multi_arm
        out = tmp_path / "dist.png"
        evaluator.plot_uplift_distribution(tau, show=False, save=True, path=str(out))
        plt.close("all")
        assert out.exists()

    def test_plot_calibration_save(self, multi_arm, evaluator, tmp_path):
        """plot_calibration respects save/path parameters."""
        t, y, tau, _, _ = multi_arm
        out = tmp_path / "calibration.png"
        evaluator.plot_calibration(t, y, tau, show=False, save=True, path=str(out))
        plt.close("all")
        assert out.exists()


class TestTauValidation:
    """Tests for the tau shape validation guard."""

    def test_wrong_tau_columns_raises(self, evaluator):
        """Methods raise ValueError when tau columns != n_treatments."""
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        tau_bad = rng.uniform(0, 1, (50, 3))  # 3 columns, evaluator expects 2
        t = pd.Series(rng.choice(["control", "treatment_A", "treatment_B"], 50))
        y = pd.Series(rng.normal(0, 1, 50))

        with pytest.raises(ValueError, match="same number of columns"):
            evaluator.compute_uplift(t, y, tau_bad)

        with pytest.raises(ValueError, match="same number of columns"):
            evaluator.plot_predicted_uplift(tau_bad, show=False)


class TestDropMissingTau:
    """Tests for _drop_missing_tau helper."""

    def test_drops_nan_rows(self, evaluator):
        """Rows with NaN tau are dropped from t, y, tau."""
        t = pd.Series(["control", "treatment_A", "treatment_B", "control"])
        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        tau = np.array([[0.1, 0.2], [np.nan, 0.3], [0.4, 0.5], [0.6, 0.7]])

        t_out, y_out, tau_out = evaluator._drop_missing_tau(t, y, tau)

        assert len(t_out) == EXPECTED_ROWS_AFTER_DROP
        assert len(y_out) == EXPECTED_ROWS_AFTER_DROP
        assert tau_out.shape[0] == EXPECTED_ROWS_AFTER_DROP
        assert np.isfinite(tau_out).all()

    def test_no_nans_unchanged(self, evaluator):
        """No-op when no NaN values present."""
        t = pd.Series(["control", "treatment_A"])
        y = pd.Series([1.0, 2.0])
        tau = np.array([[0.1, 0.2], [0.3, 0.4]])

        t_out, _y_out, tau_out = evaluator._drop_missing_tau(t, y, tau)

        assert len(t_out) == EXPECTED_ROWS_NO_DROP
        np.testing.assert_array_equal(tau_out, tau)


class TestCompareModelOverlap:
    """Tests for compare_model_overlap."""

    def test_overlap_returns_float(self, multi_arm, evaluator):
        """Default call returns a float in [0, 1]."""
        _, _, tau, tau2, _ = multi_arm
        overlap = evaluator.compare_model_overlap(tau, tau2, top_fraction=0.2)
        assert isinstance(overlap, float)
        assert 0.0 <= overlap <= 1.0

    def test_overlap_identical_models(self, multi_arm, evaluator):
        """Overlap of a model with itself should be 1.0."""
        _, _, tau, _, _ = multi_arm
        overlap = evaluator.compare_model_overlap(tau, tau, top_fraction=0.2)
        assert overlap == 1.0

    def test_overlap_detailed(self, multi_arm, evaluator):
        """detailed=True returns a DataFrame."""
        _, _, tau, tau2, _ = multi_arm
        result = evaluator.compare_model_overlap(tau, tau2, detailed=True)
        assert isinstance(result, pd.DataFrame)

    def test_overlap_mismatched_length_raises(self, evaluator):
        """Mismatched sample sizes raise ValueError."""
        tau1 = np.random.default_rng(0).uniform(0, 1, (50, 2))
        tau2 = np.random.default_rng(0).uniform(0, 1, (40, 2))
        with pytest.raises(ValueError, match="same number of observations"):
            evaluator.compare_model_overlap(tau1, tau2)


class TestCompareTreatmentRecommendations:
    """Tests for compare_treatment_recommendations."""

    def test_returns_dict(self, multi_arm, evaluator):
        """Default call returns a summary dict."""
        _, _, tau, tau2, _ = multi_arm
        result = evaluator.compare_treatment_recommendations(tau, tau2)
        assert isinstance(result, dict)
        assert "overall_agreement" in result

    def test_detailed_returns_dict(self, multi_arm, evaluator):
        """detailed=True returns dict with overall key."""
        _, _, tau, tau2, _ = multi_arm
        result = evaluator.compare_treatment_recommendations(tau, tau2, detailed=True)
        assert isinstance(result, dict)
        assert "overall" in result


class TestCompareRankCorrelation:
    """Tests for compare_rank_correlation."""

    def test_returns_float(self, multi_arm, evaluator):
        """Returns a correlation coefficient in [-1, 1]."""
        _, _, tau, tau2, _ = multi_arm
        corr = evaluator.compare_rank_correlation(tau, tau2)
        assert isinstance(corr, float)
        assert -1.0 <= corr <= 1.0

    def test_spearman_method(self, multi_arm, evaluator):
        """Spearman method also returns a float."""
        _, _, tau, tau2, _ = multi_arm
        corr = evaluator.compare_rank_correlation(tau, tau2, method="spearman")
        assert isinstance(corr, float)

    def test_identical_models_high_correlation(self, multi_arm, evaluator):
        """Self-correlation should be very high."""
        _, _, tau, _, _ = multi_arm
        corr = evaluator.compare_rank_correlation(tau, tau)
        assert corr > HIGH_CORR_THRESHOLD


class TestSummarizeTreatmentMargins:
    """Tests for summarize_treatment_margins."""

    def test_returns_dict(self, multi_arm, evaluator):
        """Returns a dict with expected summary keys."""
        _, _, tau, _, _ = multi_arm
        result = evaluator.summarize_treatment_margins(tau)
        assert isinstance(result, dict)
        assert "threshold" in result
        assert "summary" in result

    def test_with_top_fraction(self, multi_arm, evaluator):
        """Works with top_fraction filter."""
        _, _, tau, _, _ = multi_arm
        result = evaluator.summarize_treatment_margins(tau, top_fraction=0.2)
        assert isinstance(result, dict)
        assert "summary" in result


class TestCompareFeatureImportance:
    """Tests for compare_feature_importance."""

    def test_returns_dict(self, evaluator):
        """Default call returns summary dict."""
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        imp1 = rng.uniform(0, 1, N_FEATURES)
        imp2 = rng.uniform(0, 1, N_FEATURES)
        names = [f"f{i}" for i in range(N_FEATURES)]

        result = evaluator.compare_feature_importance(imp1, imp2, names, top_n=3)
        assert isinstance(result, dict)
        assert "mean_rank_diff" in result

    def test_detailed_returns_dict_with_comparison(self, evaluator):
        """detailed=True returns a dict containing a comparison DataFrame."""
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        imp1 = rng.uniform(0, 1, N_FEATURES)
        imp2 = rng.uniform(0, 1, N_FEATURES)
        names = [f"f{i}" for i in range(N_FEATURES)]

        result = evaluator.compare_feature_importance(imp1, imp2, names, top_n=3, detailed=True)
        assert isinstance(result, dict)
        assert "comparison" in result
        assert isinstance(result["comparison"], pd.DataFrame)
        assert len(result["comparison"]) == N_FEATURES


class TestAnalyzeSubgroupPerformance:
    """Tests for analyze_subgroup_performance."""

    def test_returns_dataframe(self, multi_arm, evaluator):
        """Returns a DataFrame with subgroup performance stats."""
        t, y, tau, _, X = multi_arm
        result = evaluator.analyze_subgroup_performance(tau, y, t, subgroups=X["segment"])
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0


class TestAnalyzeDisagreements:
    """Tests for analyze_disagreements."""

    def test_returns_dict(self, multi_arm, evaluator):
        """Returns a dict with disagreement summary."""
        _t, _y, tau, tau2, X = multi_arm
        result = evaluator.analyze_disagreements(tau, tau2, X, covariates=["age", "revenue"])
        assert isinstance(result, dict)
        assert "agreement_rate" in result


class TestCalibration:
    """Tests for the per-treatment calibration check."""

    def test_compute_calibration_known_values(self):
        """Predicted and observed uplift per bin match hand-computed values."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", n_bins=2)
        t = pd.Series(["control", "treatment_A"] * 4)
        y = pd.Series([10.0, 14.0, 10.0, 16.0, 20.0, 22.0, 20.0, 24.0])
        tau = np.array([4.0, 3.0, 2.0, 1.0, 0.5, 0.4, 0.3, 0.2]).reshape(-1, 1)

        result = evaluator.compute_calibration(t, y, tau)

        assert list(result.columns) == [
            "bin",
            "treatment",
            "count",
            "n_control",
            "n_treatment",
            "mean_pred_uplift",
            "mean_actual_uplift",
            "calibration_error",
        ]
        assert result["bin"].tolist() == [1, 2]
        assert result["treatment"].tolist() == ["treatment_A", "treatment_A"]
        assert result["count"].tolist() == [4, 4]
        assert result["n_control"].tolist() == [2, 2]
        assert result["n_treatment"].tolist() == [2, 2]
        np.testing.assert_allclose(result["mean_pred_uplift"], [2.5, 0.35])
        np.testing.assert_allclose(result["mean_actual_uplift"], [5.0, 3.0])
        np.testing.assert_allclose(result["calibration_error"], [2.5, 2.65])

    def test_compute_calibration_per_treatment(self):
        """Each treatment is binned on its own predictions and compared to control."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", "treatment_B", n_bins=2)
        arms = ["control", "treatment_A", "treatment_B"] * 4
        t = pd.Series(arms)
        y = pd.Series([1.0, 11.0, 100.0, 3.0, 15.0, 100.0, 5.0, 19.0, 100.0, 7.0, 23.0, 100.0])
        tau_a = np.arange(12, 0, -1, dtype=float)
        tau_b = np.arange(1, 13, dtype=float)
        tau = np.column_stack([tau_a, tau_b])

        result = evaluator.compute_calibration(t, y, tau)

        assert len(result) == EXPECTED_CALIBRATION_ROWS
        assert result["treatment"].tolist() == [
            "treatment_A",
            "treatment_A",
            "treatment_B",
            "treatment_B",
        ]
        assert result["bin"].tolist() == [1, 2, 1, 2]
        assert result["count"].tolist() == [6, 6, 6, 6]
        assert result["n_control"].tolist() == [2, 2, 2, 2]
        assert result["n_treatment"].tolist() == [2, 2, 2, 2]
        np.testing.assert_allclose(result["mean_pred_uplift"], [9.5, 3.5, 9.5, 3.5])
        np.testing.assert_allclose(result["mean_actual_uplift"], [11.0, 15.0, 94.0, 98.0])
        np.testing.assert_allclose(result["calibration_error"], [1.5, 11.5, 84.5, 94.5])

    def test_compute_calibration_missing_arm_gives_nan(self):
        """Bins without both control and treatment keep the row with a NaN observed uplift."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", n_bins=2)
        t = pd.Series(["control", "control", "treatment_A", "treatment_A"])
        y = pd.Series([10.0, 10.0, 20.0, 24.0])
        tau = np.array([4.0, 3.0, 2.0, 1.0]).reshape(-1, 1)

        result = evaluator.compute_calibration(t, y, tau)

        assert result["bin"].tolist() == [1, 2]
        assert result["n_control"].tolist() == [2, 0]
        assert result["n_treatment"].tolist() == [0, 2]
        assert result["mean_actual_uplift"].isna().all()
        assert result["calibration_error"].isna().all()
        np.testing.assert_allclose(result["mean_pred_uplift"], [3.5, 1.5])

    def test_compute_calibration_drops_missing_tau(self):
        """Rows with NaN predictions are dropped, as in the other evaluator methods."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", n_bins=2)
        t = pd.Series(["control", "treatment_A", "control", "treatment_A", "control"])
        y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        tau = np.array([[4.0], [3.0], [np.nan], [2.0], [1.0]])

        result = evaluator.compute_calibration(t, y, tau)

        assert result["count"].sum() == EXPECTED_VALID_CALIBRATION_ROWS

    def test_compute_calibration_accepts_1d_tau_for_single_treatment(self):
        """A 1D tau is accepted when the evaluator has one treatment."""
        evaluator = UpliftExploreEvaluator("control", "treatment_A", n_bins=2)
        t = pd.Series(["control", "treatment_A"] * 2)
        y = pd.Series([10.0, 14.0, 10.0, 16.0])
        tau_1d = np.array([4.0, 3.0, 2.0, 1.0])
        tau_2d = tau_1d.reshape(-1, 1)

        pd.testing.assert_frame_equal(
            evaluator.compute_calibration(t, y, tau_1d),
            evaluator.compute_calibration(t, y, tau_2d),
        )

    def test_compute_calibration_rejects_wrong_tau_columns(self, evaluator):
        """A tau with the wrong number of treatment columns raises ValueError."""
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        t = pd.Series(rng.choice(["control", "treatment_A", "treatment_B"], 50))
        y = pd.Series(rng.normal(0, 1, 50))

        with pytest.raises(ValueError, match="same number of columns"):
            evaluator.compute_calibration(t, y, rng.uniform(0, 1, (50, 3)))

        with pytest.raises(ValueError, match="same number of columns"):
            evaluator.compute_calibration(t, y, np.ones(50))

    def test_compute_calibration_rejects_row_mismatch(self, evaluator):
        """Mismatched t, y and tau lengths raise ValueError."""
        t = pd.Series(["control", "treatment_A", "control", "treatment_A"])
        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        tau = np.ones((3, 2))

        with pytest.raises(ValueError, match="same number of rows"):
            evaluator.compute_calibration(t, y, tau)

    def test_plot_calibration(self, multi_arm, evaluator):
        """Plot shows one scatter series per treatment and a perfect-calibration line."""
        t, y, tau, _, _ = multi_arm

        ax = evaluator.plot_calibration(t, y, tau, show=False)

        assert isinstance(ax, plt.Axes)
        assert ax.get_title() == "Uplift Calibration"
        assert ax.get_xlabel() == "Mean Predicted Uplift"
        assert ax.get_ylabel() == "Mean Actual Uplift"
        assert len(ax.collections) == EXPECTED_SUBPLOTS
        legend = [text.get_text() for text in ax.get_legend().get_texts()]
        assert "treatment_A" in legend
        assert "treatment_B" in legend
        assert "Perfect Calibration" in legend
        plt.close("all")

    def test_plot_calibration_custom_title(self, multi_arm, evaluator):
        """plot_calibration accepts a custom title."""
        t, y, tau, _, _ = multi_arm

        ax = evaluator.plot_calibration(t, y, tau, title="My Calibration", show=False)

        assert ax.get_title() == "My Calibration"
        plt.close("all")


class TestValidateUpliftPredictions:
    """Tests for validate_uplift_predictions."""

    def test_returns_dataframe(self, multi_arm, evaluator):
        """Returns a calibration DataFrame."""
        t, y, tau, _, _ = multi_arm
        result = evaluator.validate_uplift_predictions(tau, y, t, treatment_idx=0)
        assert isinstance(result, pd.DataFrame)
        assert "mean_pred_uplift" in result.columns
        assert "mean_actual_uplift" in result.columns

    def test_invalid_treatment_idx_1d_raises(self, evaluator):
        """Raises ValueError for 1D tau with treatment_idx != 0."""
        tau = np.random.default_rng(0).uniform(0, 1, 50)
        t = pd.Series(np.random.default_rng(0).choice(["control", "treatment_A"], 50))
        y = pd.Series(np.random.default_rng(0).normal(0, 1, 50))

        eval_1 = UpliftExploreEvaluator("control", "treatment_A")
        with pytest.raises(ValueError, match="treatment_idx=1"):
            eval_1.validate_uplift_predictions(tau, y, t, treatment_idx=1)


def _evaluate_against_truth(outcome: str, confounding: float = 0.0) -> dict[str, pd.DataFrame]:
    """Score fixed noisy predictions on simulated experiments, beside the true values."""
    policy, threshold_policy, bins, treat_all = [], [], [], []
    for seed in range(N_TRUTH_RUNS):
        data = make_uplift_data(
            N_TRUTH_SAMPLES, outcome=outcome, confounding=confounding, random_state=seed
        )
        true_tau = data.tau.to_numpy()
        noise = np.random.default_rng(seed + 1_000).normal(0.0, true_tau.std(), true_tau.shape)
        tau = true_tau + noise
        evaluator = UpliftExploreEvaluator(data.control_name, *data.treatment_names)

        recommended = evaluator.get_recommended_treatment(tau)
        estimate, low, high = evaluator.metric_ate_optimal_policy(
            data.t, data.y, tau, return_ci=True
        )
        policy.append(
            {
                "estimate": estimate,
                "low": low,
                "high": high,
                "truth": data.policy_value(recommended),
            }
        )

        # Pre-specified rule: the top offer if its predicted uplift is positive, else none.
        best = np.asarray(data.treatment_names)[tau.argmax(axis=1)]
        rule = np.where(tau.max(axis=1) > 0, best, data.control_name)
        estimate, low, high = evaluator.metric_ate_optimal_policy(
            data.t, data.y, tau, return_ci=True, threshold=0.0
        )
        threshold_policy.append(
            {"estimate": estimate, "low": low, "high": high, "truth": data.policy_value(rule)}
        )

        binned, binned_se = evaluator.compute_binned_actual_uplift(
            data.t, data.y, tau, return_se=True
        )
        rows = np.arange(len(recommended))
        true_gain = true_tau[rows, data.tau.columns.get_indexer(recommended)]
        bin_of_row = assign_bins(pd.Series(compute_best_uplift(tau)), evaluator.n_bins)
        bins.append(
            pd.DataFrame(
                {
                    "estimate": binned["combined_uplift"].to_numpy(),
                    "se": binned_se["se_combined"].to_numpy(),
                    "truth": pd.Series(true_gain).groupby(bin_of_row.to_numpy()).mean().to_numpy(),
                }
            )
        )

        for name in data.treatment_names:
            gain, gain_se = evaluator.compute_cumulative_gain_table(
                data.t, data.y, tau, treatment_name=name, return_se=True
            )
            treat_all.append(
                {
                    "estimate": gain["cum_incremental_uplift"].iloc[-1],
                    "se": gain_se.iloc[-1],
                    "truth": data.ate[name],
                }
            )
    return {
        "policy": pd.DataFrame(policy),
        "threshold_policy": pd.DataFrame(threshold_policy),
        "bins": pd.concat(bins, ignore_index=True),
        "treat_all": pd.DataFrame(treat_all),
    }


def _coverage(frame: pd.DataFrame) -> float:
    if "se" in frame:
        return float(((frame["estimate"] - frame["truth"]).abs() <= Z_95 * frame["se"]).mean())
    return float(((frame["low"] <= frame["truth"]) & (frame["truth"] <= frame["high"])).mean())


@pytest.fixture(scope="module", params=["binary", "continuous"])
def truth_runs(request) -> dict[str, pd.DataFrame]:
    return _evaluate_against_truth(request.param)


class TestAgainstGroundTruth:
    """On randomized data with known uplift, estimates and intervals must match the truth."""

    @pytest.mark.parametrize("policy", ["policy", "threshold_policy"])
    def test_policy_value_interval_covers_truth(self, truth_runs, policy):
        assert _coverage(truth_runs[policy]) >= MIN_COVERAGE

    @pytest.mark.parametrize("policy", ["policy", "threshold_policy"])
    def test_policy_value_estimate_is_unbiased(self, truth_runs, policy):
        error = truth_runs[policy]["estimate"] - truth_runs[policy]["truth"]
        assert abs(error.mean()) <= 3 * error.std() / np.sqrt(len(error))

    def test_binned_uplift_intervals_cover_truth(self, truth_runs):
        assert _coverage(truth_runs["bins"]) >= MIN_COVERAGE

    def test_treat_all_intervals_cover_true_ate(self, truth_runs):
        assert _coverage(truth_runs["treat_all"]) >= MIN_COVERAGE

    def test_intervals_miss_truth_without_randomization(self):
        confounded = _evaluate_against_truth("binary", confounding=1.0)
        assert _coverage(confounded["policy"]) <= MAX_CONFOUNDED_COVERAGE


class TestGainCurveSummaryBox:
    """The multi-treatment summary box compares the plotted policy with treating everyone."""

    @staticmethod
    def _box_lines(data, tau) -> list[str]:
        evaluator = UpliftExploreEvaluator(data.control_name, *data.treatment_names)
        evaluator.plot_cumulative_gain_curve(data.t, data.y, tau, show_ci=False, show=False)
        lines = [text.get_text() for text in plt.gcf().findobj(Text)]
        plt.close("all")
        return lines

    @staticmethod
    def _expected(data, tau) -> list[str]:
        evaluator = UpliftExploreEvaluator(data.control_name, *data.treatment_names)
        curve = evaluator.compute_cumulative_gain_table(data.t, data.y, tau)
        peak = max(0.0, curve["cum_incremental_uplift"].max())
        expected = []
        for name in data.treatment_names:
            everyone = evaluator.compute_cumulative_gain_table(
                data.t, data.y, tau, treatment_name=name
            )["cum_incremental_uplift"].iloc[-1]
            margin = peak - everyone
            sign = "+" if margin >= 0 else "-"
            expected.append(f"Gain over giving everyone {name}: {sign}${abs(margin):,.2f}/customer")
        return expected

    def test_reports_policy_minus_each_treat_all_value(self):
        data = make_uplift_data(N_TRUTH_SAMPLES, outcome="continuous", random_state=0)
        tau = data.tau.to_numpy()
        lines = self._box_lines(data, tau)
        for line in self._expected(data, tau):
            assert line in lines

    def test_negative_margin_has_a_minus_sign(self):
        data = make_uplift_data(N_TRUTH_SAMPLES, outcome="continuous", random_state=0)
        tau = -data.tau.to_numpy()
        lines = self._box_lines(data, tau)
        expected = self._expected(data, tau)
        assert any(": -$" in line for line in expected)
        for line in expected:
            assert line in lines


class TestPolicyThreshold:
    """metric_ate_optimal_policy with a threshold leaves low-uplift customers untreated."""

    def test_nobody_clears_the_threshold(self):
        data = make_uplift_data(N_TRUTH_SAMPLES, random_state=0)
        evaluator = UpliftExploreEvaluator(data.control_name, *data.treatment_names)
        tau = data.tau.to_numpy()
        value, low, high = evaluator.metric_ate_optimal_policy(
            data.t, data.y, tau, return_ci=True, threshold=float(tau.max()) + 1.0
        )
        assert (value, low, high) == (0.0, 0.0, 0.0)

    def test_threshold_with_one_named_treatment_is_rejected(self):
        data = make_uplift_data(1_000, random_state=0)
        evaluator = UpliftExploreEvaluator(data.control_name, *data.treatment_names)
        with pytest.raises(ValueError, match="threshold"):
            evaluator.metric_ate_optimal_policy(
                data.t, data.y, data.tau.to_numpy(), treatment_name="discount", threshold=0.0
            )


# Each call takes (evaluator, t, y, tau, X) and returns what the method returns.
INDEX_CASES = {
    "compute_uplift": lambda ev, t, y, tau, X: ev.compute_uplift(t, y, tau),
    "compute_binned_uplift": lambda ev, t, y, tau, X: ev.compute_binned_uplift(t, y, tau),
    "compute_binned_actual_uplift": lambda ev, t, y, tau, X: ev.compute_binned_actual_uplift(
        t, y, tau
    ),
    "compute_calibration": lambda ev, t, y, tau, X: ev.compute_calibration(t, y, tau),
    "compute_cumulative_gain_table": lambda ev, t, y, tau, X: ev.compute_cumulative_gain_table(
        t, y, tau
    ),
    "metric_ate_optimal_policy": lambda ev, t, y, tau, X: ev.metric_ate_optimal_policy(
        t, y, tau, return_ci=True
    ),
    "metric_ate_optimal_policy_threshold": lambda ev, t, y, tau, X: ev.metric_ate_optimal_policy(
        t, y, tau, return_ci=True, threshold=0.0
    ),
    "metric_max_business_value": lambda ev, t, y, tau, X: ev.metric_max_business_value(t, y, tau),
    "metric_avg_value_at_coverage": lambda ev, t, y, tau, X: ev.metric_avg_value_at_coverage(
        t, y, tau
    ),
    "permutation_test": lambda ev, t, y, tau, X: ev.permutation_test(t, y, tau, n_permutations=5),
    "validate_uplift_predictions": lambda ev, t, y, tau, X: ev.validate_uplift_predictions(
        tau, y, t, treatment_idx=0
    ),
    "describe_average_customer": lambda ev, t, y, tau, X: ev.describe_average_customer(
        tau, X, ["tenure_months", "is_member", "frequency"]
    ),
}


def _assert_same_result(expected, actual) -> None:
    """Assert two results match row by row, ignoring the index labels of the inputs."""
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(
            expected.reset_index(drop=True), actual.reset_index(drop=True), check_dtype=False
        )
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            _assert_same_result(expected[key], actual[key])
    elif isinstance(expected, tuple | list):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual, strict=True):
            _assert_same_result(left, right)
    elif isinstance(expected, str):
        assert expected == actual
    else:
        np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float))


@pytest.fixture(scope="module")
def index_data():
    data = make_uplift_data(4_000, outcome="continuous", random_state=DEFAULT_RANDOM_SEED)
    evaluator = UpliftExploreEvaluator(data.control_name, *data.treatment_names)
    return evaluator, data.t, data.y, data.tau.to_numpy(), data.X


class TestInputIndex:
    """Results depend on row order only, not on the index labels of t, y and X.

    A held-out set from ``train_test_split`` keeps the original, shuffled labels; matching
    rows by label instead of position would silently pair customers with the wrong
    recommendations.
    """

    @pytest.mark.parametrize("index", ["shuffled", "offset"])
    @pytest.mark.parametrize("case", INDEX_CASES)
    def test_index_labels_do_not_change_the_result(self, index_data, case, index):
        evaluator, t, y, tau, X = index_data
        n = len(t)
        labels = (
            np.random.default_rng(0).permutation(n) if index == "shuffled" else np.arange(n) + n
        )
        relabelled = [frame.set_axis(labels) for frame in (t, y, X)]
        expected = INDEX_CASES[case](evaluator, t, y, tau, X)
        actual = INDEX_CASES[case](evaluator, *relabelled[:2], tau, relabelled[2])
        _assert_same_result(expected, actual)


def _figure_text(fig: plt.Figure) -> str:
    return " ".join(text.get_text() for text in fig.findobj(Text))


class TestRolloutThresholdLabel:
    """The rollout threshold is shown to two decimals in legends and footnotes."""

    THRESHOLD = 0.6243424415588379

    @pytest.fixture
    def exploit_data(self):
        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        n = 400
        recipe = pd.Series(rng.choice(["control", "model"], n))
        y = pd.Series(rng.normal(10, 2, n))
        tau = rng.uniform(-1, 2, (n, 2))
        return recipe, y, tau

    def test_actual_uplift_legend_and_footnote(self, exploit_data):
        recipe, y, tau = exploit_data
        evaluator = UpliftExploitEvaluator("control", "model", n_bins=CUSTOM_N_BINS)
        ax = evaluator.plot_binned_actual_uplift(recipe, y, tau, rollout_threshold=self.THRESHOLD)
        legend = [text.get_text() for text in ax.get_legend().get_texts()]
        text = _figure_text(ax.figure)
        plt.close("all")
        assert "Rollout threshold (τ ≥ 0.62)" in legend
        assert "rollout threshold (τ ≥ 0.62);" in text
        assert "0.624" not in text

    def test_deployment_mix_footnote(self, exploit_data):
        _, _, tau = exploit_data
        evaluator = UpliftExploitEvaluator("control", "model", n_bins=CUSTOM_N_BINS)
        evaluator.plot_binned_deployment_mix(tau, rollout_threshold=self.THRESHOLD)
        text = _figure_text(plt.gcf())
        plt.close("all")
        assert "if > 0.62," in text
        assert "0.624" not in text
