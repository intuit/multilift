import numpy as np
import pandas as pd
import pytest

from multilift.datasets import (
    DEFAULT_CONTACT_COST,
    TREATMENTS,
    UpliftDataset,
    make_uplift_data,
)
from multilift.uplift import UpliftClassifierPipeline

DEFAULT_RANDOM_SEED = 42
N_LARGE = 100_000
N_SMALL = 500
MAX_BUYER_SHARE = 0.5
BASELINE_RANGE = (0.10, 0.17)
TOL = 1e-9
DISCOUNT_COST = 0.05
MIN_WINNING_SHARE = 0.15
MIN_HURT_SHARE = 0.2
MIN_PROPENSITY_SPREAD = 0.05
FEATURES = [
    "tenure_months",
    "is_member",
    "frequency",
    "recency_days",
    "avg_order_value",
    "discount_affinity",
    "channel",
    "region",
]


@pytest.fixture(scope="module")
def binary_data() -> UpliftDataset:
    return make_uplift_data(N_LARGE, random_state=DEFAULT_RANDOM_SEED)


@pytest.fixture(scope="module")
def continuous_data() -> UpliftDataset:
    return make_uplift_data(N_LARGE, outcome="continuous", random_state=DEFAULT_RANDOM_SEED)


class TestStructure:
    def test_shapes_and_columns(self):
        data = make_uplift_data(N_SMALL, random_state=DEFAULT_RANDOM_SEED)
        arms = ["control", *TREATMENTS]

        assert list(data.X.columns) == [*FEATURES, "noise_1", "noise_2"]
        assert len(data.X) == len(data.t) == len(data.y) == N_SMALL
        assert list(data.mu.columns) == arms
        assert list(data.propensity.columns) == arms
        assert list(data.tau.columns) == list(TREATMENTS)
        assert data.control_name == "control"
        assert data.treatment_names == TREATMENTS
        assert set(data.t) <= set(arms)

    def test_binary_outcome_is_zero_one(self, binary_data):
        assert binary_data.y.name == "converted"
        assert set(binary_data.y.unique()) == {0, 1}

    def test_continuous_outcome_is_net_revenue(self, continuous_data):
        y, t = continuous_data.y, continuous_data.t
        assert y.name == "net_revenue"
        assert (y[t == "control"] >= 0).all()
        assert 0 < (y[t == "control"] > 0).mean() < MAX_BUYER_SHARE
        # A contacted customer who does not buy costs the contact and nothing else.
        assert (y[t != "control"] == -DEFAULT_CONTACT_COST).mean() > 1 - MAX_BUYER_SHARE

    def test_noise_features(self):
        data = make_uplift_data(100, n_noise_features=0, random_state=DEFAULT_RANDOM_SEED)
        assert list(data.X.columns) == FEATURES

        data = make_uplift_data(100, n_noise_features=4, random_state=DEFAULT_RANDOM_SEED)
        assert data.X.columns[-4:].tolist() == [f"noise_{i}" for i in range(1, 5)]

    def test_treatment_subset_and_control_name(self):
        data = make_uplift_data(
            1_000,
            treatments=["loyalty_points"],
            control_name="holdout",
            random_state=DEFAULT_RANDOM_SEED,
        )
        assert set(data.t) == {"holdout", "loyalty_points"}
        assert list(data.mu.columns) == ["holdout", "loyalty_points"]
        assert data.treatment_names == ("loyalty_points",)

    def test_repr_is_a_summary(self):
        text = repr(make_uplift_data(50, random_state=DEFAULT_RANDOM_SEED))
        assert text.startswith("UpliftDataset(n_samples=50, n_features=10, outcome='binary'")
        assert "\n" not in text

    def test_subset_keeps_truth_aligned(self, binary_data):
        rows = np.array([5, 2, 9])
        part = binary_data.subset(rows)

        assert list(part.X.index) == [0, 1, 2]
        pd.testing.assert_frame_equal(part.X, binary_data.X.iloc[rows].reset_index(drop=True))
        pd.testing.assert_series_equal(part.y, binary_data.y.iloc[rows].reset_index(drop=True))
        pd.testing.assert_frame_equal(part.tau, binary_data.tau.iloc[rows].reset_index(drop=True))
        assert part.treatment_names == binary_data.treatment_names
        assert part.outcome == binary_data.outcome

    def test_frozen(self, binary_data):
        with pytest.raises(AttributeError):
            binary_data.outcome = "continuous"


class TestReproducibility:
    def test_same_seed_same_data(self):
        first = make_uplift_data(2_000, outcome="continuous", random_state=7)
        second = make_uplift_data(2_000, outcome="continuous", random_state=7)
        pd.testing.assert_frame_equal(first.X, second.X)
        pd.testing.assert_series_equal(first.t, second.t)
        pd.testing.assert_series_equal(first.y, second.y)
        pd.testing.assert_frame_equal(first.tau, second.tau)

    def test_different_seed_different_data(self):
        first = make_uplift_data(2_000, random_state=1)
        second = make_uplift_data(2_000, random_state=2)
        assert not first.X.equals(second.X)

    def test_accepts_generator(self):
        first = make_uplift_data(500, random_state=np.random.default_rng(3))
        second = make_uplift_data(500, random_state=np.random.default_rng(3))
        pd.testing.assert_series_equal(first.y, second.y)


class TestGroundTruth:
    def test_binary_mu_is_probability(self, binary_data):
        assert ((binary_data.mu > 0) & (binary_data.mu < 1)).all().all()

    def test_ate_is_mean_tau(self, binary_data):
        pd.testing.assert_series_equal(binary_data.ate, binary_data.tau.mean().rename("ate"))

    @pytest.mark.parametrize("data_name", ["binary_data", "continuous_data"])
    def test_observed_mean_matches_truth_per_arm(self, request, data_name):
        data = request.getfixturevalue(data_name)
        for arm in data.mu.columns:
            in_arm = data.t == arm
            expected = data.mu.loc[in_arm, arm].mean()
            assert data.y[in_arm].mean() == pytest.approx(expected, rel=0.05)

    def test_baseline_conversion_rate(self, binary_data):
        low, high = BASELINE_RANGE
        assert low < binary_data.mu["control"].mean() < high

    def test_no_heterogeneity_gives_constant_conversion_effect(self, binary_data):
        flat = make_uplift_data(N_LARGE, heterogeneity=0.0, random_state=DEFAULT_RANDOM_SEED)
        assert (flat.tau.std() < TOL).all()
        np.testing.assert_allclose(flat.ate, binary_data.ate, atol=1e-3)

    def test_zero_effect_scale_changes_nothing_on_conversion(self):
        data = make_uplift_data(1_000, effect_scale=0.0, random_state=DEFAULT_RANDOM_SEED)
        assert (data.tau.abs() < TOL).all().all()

    def test_zero_effect_scale_leaves_only_the_costs(self):
        data = make_uplift_data(
            1_000, outcome="continuous", effect_scale=0.0, random_state=DEFAULT_RANDOM_SEED
        )
        assert (data.tau < 0).all().all()

    def test_contact_cost_shifts_every_offer_by_that_amount(self):
        free = make_uplift_data(
            1_000, outcome="continuous", contact_cost=0.0, random_state=DEFAULT_RANDOM_SEED
        )
        costly = make_uplift_data(
            1_000, outcome="continuous", contact_cost=2.0, random_state=DEFAULT_RANDOM_SEED
        )
        np.testing.assert_allclose(costly.tau, free.tau - 2.0)
        treated = free.t != "control"
        np.testing.assert_allclose(costly.y[treated], free.y[treated] - 2.0, atol=0.006)
        pd.testing.assert_series_equal(costly.y[~treated], free.y[~treated])

    def test_binary_outcome_has_no_contact_cost(self):
        default = make_uplift_data(1_000, random_state=DEFAULT_RANDOM_SEED)
        free = make_uplift_data(1_000, contact_cost=0.0, random_state=DEFAULT_RANDOM_SEED)
        pd.testing.assert_frame_equal(default.tau, free.tau)

    def test_effect_scale_multiplies_average_effect(self, binary_data):
        half = make_uplift_data(N_LARGE, effect_scale=0.5, random_state=DEFAULT_RANDOM_SEED)
        np.testing.assert_allclose(half.ate, binary_data.ate / 2, rtol=0.02)


class TestAssignment:
    def test_randomized_propensity_is_constant(self, binary_data):
        assert np.allclose(binary_data.propensity.to_numpy(), 0.25)
        shares = binary_data.t.value_counts(normalize=True)
        assert np.allclose(shares.to_numpy(), 0.25, atol=0.01)

    def test_treatment_shares(self):
        data = make_uplift_data(
            50_000, treatment_shares=[2, 1, 1, 0.5], random_state=DEFAULT_RANDOM_SEED
        )
        expected = pd.Series([2, 1, 1, 0.5], index=["control", *TREATMENTS]) / 4.5
        np.testing.assert_allclose(data.propensity.iloc[0], expected)
        shares = data.t.value_counts(normalize=True).reindex(expected.index)
        np.testing.assert_allclose(shares, expected, atol=0.01)

    def test_confounding_targets_likely_buyers(self):
        data = make_uplift_data(50_000, confounding=1.0, random_state=DEFAULT_RANDOM_SEED)
        np.testing.assert_allclose(data.propensity.sum(axis=1), 1.0)
        assert data.propensity["control"].std() > MIN_PROPENSITY_SPREAD

        treated = data.t != "control"
        baseline = data.mu["control"]
        assert baseline[treated].mean() > baseline[~treated].mean() + 0.02

        naive = data.y[data.t == "discount"].mean() - data.y[~treated].mean()
        assert naive > 2 * data.ate["discount"]


class TestPolicy:
    def test_optimal_treatment_is_best_positive_arm(self, binary_data):
        best = binary_data.optimal_treatment()
        assert best.name == "optimal_treatment"
        treated = best != "control"
        chosen = binary_data.tau.to_numpy()[
            np.flatnonzero(treated), binary_data.tau.columns.get_indexer(best[treated])
        ]
        np.testing.assert_allclose(chosen, binary_data.tau[treated].max(axis=1))
        assert (binary_data.tau[~treated].max(axis=1) <= 0).all()

    def test_costs_shift_customers_to_control(self, binary_data):
        assert (
            binary_data.optimal_treatment(costs=dict.fromkeys(TREATMENTS, 1.0)) == "control"
        ).all()

        cheap = (binary_data.optimal_treatment() == "control").mean()
        costly = (
            binary_data.optimal_treatment(costs={"discount": DISCOUNT_COST}) == "control"
        ).mean()
        assert costly > cheap

    def test_policy_value_of_control_is_zero(self, binary_data):
        assert binary_data.policy_value(["control"] * len(binary_data.t)) == 0.0

    def test_treat_all_policy_value_is_ate(self, binary_data):
        for name in TREATMENTS:
            value = binary_data.policy_value(np.full(len(binary_data.t), name))
            assert value == pytest.approx(binary_data.ate[name])

    def test_policy_value_with_costs(self, binary_data):
        policy = ["discount"] * len(binary_data.t)
        value = binary_data.policy_value(policy, costs={"discount": 0.01})
        assert value == pytest.approx(binary_data.ate["discount"] - 0.01)

    @pytest.mark.parametrize("data_name", ["binary_data", "continuous_data"])
    def test_targeting_beats_every_single_offer(self, request, data_name):
        data = request.getfixturevalue(data_name)
        oracle = data.policy_value(data.optimal_treatment())
        best_single = max(data.ate)
        assert oracle > 1.5 * best_single

    def test_every_offer_wins_for_a_real_segment(self, binary_data):
        shares = binary_data.optimal_treatment().value_counts(normalize=True)
        for name in TREATMENTS:
            assert shares[name] > MIN_WINNING_SHARE

    def test_some_customers_are_hurt_by_the_discount(self, continuous_data):
        assert (continuous_data.tau["discount"] < 0).mean() > MIN_HURT_SHARE

    @pytest.mark.parametrize(
        ("policy", "match"),
        [(["control"] * 3, "one entry per row"), (["control"] * 9 + ["coupon"], "unknown arms")],
    )
    def test_policy_value_validation(self, policy, match):
        data = make_uplift_data(10, random_state=DEFAULT_RANDOM_SEED)
        with pytest.raises(ValueError, match=match):
            data.policy_value(policy)

    def test_unknown_cost_raises(self, binary_data):
        with pytest.raises(ValueError, match="unknown treatments"):
            binary_data.optimal_treatment(costs={"coupon": 1.0})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_samples": 0}, "n_samples"),
        ({"n_samples": 10.5}, "n_samples"),
        ({"n_samples": True}, "n_samples"),
        ({"outcome": "count"}, "outcome"),
        ({"treatments": []}, "at least one"),
        ({"treatments": ["coupon"]}, "Unknown treatments"),
        ({"treatments": ["discount", "discount"]}, "unique"),
        ({"control_name": "discount"}, "clashes"),
        ({"treatment_shares": [1, 1]}, "one share per arm"),
        ({"treatment_shares": [1, 1, 0, 1]}, "positive"),
        ({"heterogeneity": -1}, "heterogeneity"),
        ({"effect_scale": float("nan")}, "effect_scale"),
        ({"confounding": -0.5}, "confounding"),
        ({"n_noise_features": -1}, "n_noise_features"),
        ({"contact_cost": -1.0, "outcome": "continuous"}, "contact_cost"),
        ({"contact_cost": 1.0}, "only to outcome='continuous'"),
    ],
)
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_uplift_data(**{"n_samples": 100, **kwargs})


def test_pipeline_targeting_beats_treating_everyone():
    data = make_uplift_data(40_000, random_state=DEFAULT_RANDOM_SEED)
    rows = np.random.default_rng(DEFAULT_RANDOM_SEED).permutation(len(data.y))
    train, test = data.subset(rows[:20_000]), data.subset(rows[20_000:])

    pipeline = UpliftClassifierPipeline(
        "control", *TREATMENTS, model_type="T", n_estimators=200, learning_rate=0.05, n_jobs=1
    )
    pipeline.fit(train.X, train.t, train.y)
    model_value = test.policy_value(pipeline.policy(test.X)["policy"])

    assert model_value > 1.1 * max(test.ate)
    assert model_value < test.policy_value(test.optimal_treatment())
