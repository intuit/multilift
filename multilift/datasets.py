"""Synthetic datasets for multi-treatment uplift modeling."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

from multilift.typing import NDArray, PandasDF, Series

TREATMENTS = ("discount", "free_shipping", "loyalty_points")

_OUTCOMES = ("binary", "continuous")
_PROB_FLOOR = 1e-3
_ORDER_VALUE_SIGMA = 0.3
# What each offer costs the seller on every order it applies to: the share of the order value
# kept, and a fixed amount per order.
_KEEP_SHARE = {"discount": 0.8, "free_shipping": 1.0, "loyalty_points": 0.95}
_COST_PER_ORDER = {"discount": 0.0, "free_shipping": 5.0, "loyalty_points": 0.0}
DEFAULT_CONTACT_COST = 1.5


@dataclass(frozen=True, repr=False, eq=False)
class UpliftDataset:
    """
    A synthetic uplift dataset with its ground truth.

    Returned by :func:`make_uplift_data`. ``X``, ``t`` and ``y`` are what an analyst would
    observe; ``mu``, ``tau`` and ``propensity`` are known only because the data is simulated,
    and let you check a model or an evaluation against the truth.

    Attributes
    ----------
    X : PandasDF
        Customer features.
    t : Series
        Arm each customer was assigned to.
    y : Series
        Observed outcome under the assigned arm.
    mu : PandasDF
        Expected outcome under every arm, one column per arm, control first.
    propensity : PandasDF
        Probability of assignment to each arm, one column per arm, control first.
    outcome : str
        ``"binary"`` (conversion) or ``"continuous"`` (net revenue).
    """

    X: PandasDF
    t: Series
    y: Series
    mu: PandasDF
    propensity: PandasDF
    outcome: str

    def __repr__(self) -> str:
        """Return a short summary instead of the full frames."""
        return (
            f"UpliftDataset(n_samples={len(self.X)}, n_features={self.X.shape[1]}, "
            f"outcome={self.outcome!r}, arms=[{', '.join(self.mu.columns)}])"
        )

    @property
    def control_name(self) -> str:
        """Name of the control arm."""
        return str(self.mu.columns[0])

    @property
    def treatment_names(self) -> tuple[str, ...]:
        """Names of the treatment arms."""
        return tuple(self.mu.columns[1:])

    @cached_property
    def tau(self) -> PandasDF:
        """True uplift of each treatment over control, one column per treatment."""
        return self.mu.iloc[:, 1:].sub(self.mu.iloc[:, 0], axis=0)

    @property
    def ate(self) -> Series:
        """True average treatment effect of each treatment over control."""
        return self.tau.mean().rename("ate")

    def subset(self, rows: Sequence[int] | NDArray) -> "UpliftDataset":
        """
        Return the dataset restricted to the given row positions, with the truth kept aligned.

        Parameters
        ----------
        rows : sequence of int or NDArray
            Row positions to keep, for example one side of a train/test split.

        Returns
        -------
        UpliftDataset
            A new dataset whose frames are indexed from zero.
        """

        def take(frame):
            return frame.iloc[rows].reset_index(drop=True)

        return replace(
            self,
            X=take(self.X),
            t=take(self.t),
            y=take(self.y),
            mu=take(self.mu),
            propensity=take(self.propensity),
        )

    def _net_tau(self, costs: Mapping[str, float] | None) -> PandasDF:
        if not costs:
            return self.tau
        unknown = set(costs) - set(self.treatment_names)
        if unknown:
            raise ValueError(f"costs has unknown treatments: {sorted(unknown)}")
        return self.tau - pd.Series(costs, dtype=float).reindex(self.tau.columns, fill_value=0.0)

    def optimal_treatment(self, costs: Mapping[str, float] | None = None) -> Series:
        """
        Return the best arm for each customer under the true uplift.

        Parameters
        ----------
        costs : Mapping[str, float], optional
            Cost per treated customer, in outcome units, subtracted from the uplift.
            Treatments not listed cost nothing. Unlike a pipeline's ``policy(threshold=...)``,
            which drops arms below a cutoff and then picks the highest raw uplift, costs
            change which arm is best.

        Returns
        -------
        Series
            The treatment with the highest positive net uplift, or the control name when no
            treatment has one.

        Raises
        ------
        ValueError
            If ``costs`` names a treatment that is not in the dataset.
        """
        net = self._net_tau(costs)
        best = net.idxmax(axis=1).where(net.max(axis=1) > 0, self.control_name)
        return best.rename("optimal_treatment")

    def policy_value(
        self, policy: Series | Sequence[str] | NDArray, costs: Mapping[str, float] | None = None
    ) -> float:
        """
        Return the true average gain per customer of a policy over treating no one.

        Parameters
        ----------
        policy : Series, sequence of str or NDArray
            Arm assigned to each customer, in the row order of ``X``. Use the control name for
            customers who are not treated.
        costs : Mapping[str, float], optional
            Cost per treated customer, in outcome units. Treatments not listed cost nothing.

        Returns
        -------
        float
            Mean of the true net uplift of the assigned arm, with control counted as zero.

        Raises
        ------
        ValueError
            If ``policy`` has the wrong length or names an unknown arm, or ``costs`` names an
            unknown treatment.
        """
        assigned = np.asarray(policy)
        if assigned.shape != (len(self.tau),):
            raise ValueError(
                f"policy must have one entry per row: expected {len(self.tau)}, "
                f"got shape {assigned.shape}"
            )
        cols = self.mu.columns.get_indexer(pd.Index(assigned))
        if (cols < 0).any():
            unknown = sorted({str(a) for a in assigned[cols < 0]})
            raise ValueError(f"policy has unknown arms: {unknown}")
        gains = self._net_tau(costs).reindex(columns=self.mu.columns, fill_value=0.0)
        return float(gains.to_numpy()[np.arange(len(gains)), cols].mean())


def _make_features(rng: np.random.Generator, n: int, n_noise: int) -> PandasDF:
    tenure = np.clip(np.round(rng.gamma(2.0, 15.0, n)), 1, 120).astype(int)
    is_member = (rng.random(n) < expit((tenure - 30) / 12)).astype(int)
    frequency = np.minimum(rng.poisson(1.0 + 0.05 * tenure + 2.0 * is_member), 30)
    recency = np.clip(np.round(rng.exponential(120.0 / (1.0 + frequency))) + 1, 1, 365)
    features = {
        "tenure_months": tenure,
        "is_member": is_member,
        "frequency": frequency.astype(int),
        "recency_days": recency.astype(int),
        "avg_order_value": np.round(rng.lognormal(math.log(55.0), 0.45, n), 2),
        "discount_affinity": np.round(rng.beta(2.0, 5.0, n), 3),
        "channel": rng.choice(["web", "app", "store"], n, p=[0.5, 0.35, 0.15]),
        "region": rng.choice(["urban", "suburban", "rural"], n, p=[0.4, 0.4, 0.2]),
    }
    for i in range(n_noise):
        features[f"noise_{i + 1}"] = rng.normal(0.0, 1.0, n)
    return pd.DataFrame(features)


def _baseline_logit(X: PandasDF) -> NDArray:
    return (
        -2.35
        + 0.6 * (np.log1p(X["frequency"]) - 1.5)
        - 0.7 * (np.log(X["recency_days"]) - 3.0)
        + 0.3 * X["is_member"]
        + 0.2 * (X["channel"] == "app")
        - 0.1 * (X["channel"] == "store")
    ).to_numpy(dtype=float)


def _raw_effects(X: PandasDF) -> dict[str, NDArray]:
    """Uplift in conversion probability of each offer, before scaling."""
    affinity = X["discount_affinity"].to_numpy(dtype=float)
    recency = X["recency_days"].to_numpy(dtype=float)
    frequency = X["frequency"].to_numpy(dtype=float)
    order_value = X["avg_order_value"].to_numpy(dtype=float)
    tenure = X["tenure_months"].to_numpy(dtype=float)
    member = X["is_member"].to_numpy(dtype=float)
    rural = (X["region"] == "rural").to_numpy(dtype=float)

    # Any contact puts off very recent heavy buyers a little.
    annoyance = -0.08 * expit((14 - recency) / 4) * expit((frequency - 6) / 1.5)
    small_basket = expit((50 - order_value) / 8)
    effects = {
        # Price-sensitive customers who have lapsed.
        "discount": 0.28 * expit((affinity - 0.35) / 0.07) * expit((recency - 45) / 15),
        # Frequent shoppers with small baskets, more so where shipping costs more.
        "free_shipping": 0.24 * (1 + 0.4 * rural) * expit((frequency - 4) / 1.2) * small_basket,
        # Long-tenure loyalty members.
        "loyalty_points": 0.22 * member * expit((tenure - 36) / 8),
    }
    return {name: effect + annoyance for name, effect in effects.items()}


def _conversion_probabilities(
    X: PandasDF,
    base_logit: NDArray,
    treatments: tuple[str, ...],
    heterogeneity: float,
    effect_scale: float,
) -> NDArray:
    """Conversion probability under each arm, control first, one column per arm."""
    raw = _raw_effects(X)
    prob = [expit(base_logit)]
    for name in treatments:
        average = raw[name].mean()
        effect = effect_scale * (average + heterogeneity * (raw[name] - average))
        prob.append(np.clip(prob[0] + effect, _PROB_FLOOR, 1 - _PROB_FLOOR))
    return np.column_stack(prob)


def _net_revenue(
    rng: np.random.Generator,
    order_value: NDArray,
    prob_matrix: NDArray,
    converted: NDArray,
    arm_index: NDArray,
    treatments: tuple[str, ...],
    contact_cost: float,
) -> tuple[NDArray, NDArray]:
    """Return the expected net revenue under every arm and the observed net revenue."""
    keep = np.array([1.0, *(_KEEP_SHARE[name] for name in treatments)])
    per_order = np.array([0.0, *(_COST_PER_ORDER[name] for name in treatments)])
    contact = np.array([0.0, *([contact_cost] * len(treatments))])
    expected = prob_matrix * (order_value[:, None] * keep - per_order) - contact
    noise = rng.lognormal(-(_ORDER_VALUE_SIGMA**2) / 2, _ORDER_VALUE_SIGMA, len(order_value))
    order = order_value * noise * keep[arm_index] - per_order[arm_index]
    return expected, converted * order - contact[arm_index]


def _sample_arms(rng: np.random.Generator, propensity: NDArray) -> NDArray:
    """Draw one arm index per row from its assignment probabilities."""
    draws = (rng.random(len(propensity))[:, None] > propensity.cumsum(axis=1)).sum(axis=1)
    return np.minimum(draws, propensity.shape[1] - 1)


def _check_count(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _check_arms(treatments: tuple[str, ...], control_name: str) -> None:
    if not treatments:
        raise ValueError("treatments must name at least one treatment")
    unknown = [name for name in treatments if name not in TREATMENTS]
    if unknown:
        raise ValueError(f"Unknown treatments {unknown}; choose from {TREATMENTS}")
    if len(set(treatments)) != len(treatments):
        raise ValueError(f"treatments must be unique, got {list(treatments)}")
    if control_name in treatments:
        raise ValueError(f"control_name {control_name!r} clashes with a treatment name")


def _check_shares(shares: tuple[float, ...] | None, n_arms: int) -> None:
    if shares is None:
        return
    if len(shares) != n_arms:
        raise ValueError(
            f"treatment_shares needs one share per arm (control first): expected "
            f"{n_arms}, got {len(shares)}"
        )
    if not all(math.isfinite(s) and s > 0 for s in shares):
        raise ValueError(f"treatment_shares must be positive and finite, got {list(shares)}")


def _check_non_negative(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be non-negative and finite, got {value!r}")


def _propensity(
    base_logit: NDArray, n_arms: int, shares: tuple[float, ...] | None, confounding: float
) -> NDArray:
    weights = np.ones(n_arms) if shares is None else np.asarray(shares)
    logits = np.tile(np.log(weights / weights.sum()), (len(base_logit), 1))
    if confounding > 0:
        z = (base_logit - base_logit.mean()) / (base_logit.std() or 1.0)
        logits[:, 1:] += confounding * z[:, None]
    return softmax(logits, axis=1)


def make_uplift_data(
    n_samples: int = 10_000,
    *,
    outcome: Literal["binary", "continuous"] = "binary",
    treatments: Sequence[str] = TREATMENTS,
    control_name: str = "control",
    treatment_shares: Sequence[float] | None = None,
    heterogeneity: float = 1.0,
    effect_scale: float = 1.0,
    confounding: float = 0.0,
    contact_cost: float | None = None,
    n_noise_features: int = 2,
    random_state: int | np.random.Generator | None = None,
) -> UpliftDataset:
    """
    Simulate a marketing experiment with several offers and known treatment effects.

    Each customer gets no offer (control) or one of up to three offers: ``"discount"``,
    ``"free_shipping"`` or ``"loyalty_points"``. Each offer works only for its own kind of
    customer and, on revenue, costs money everywhere else. So the best policy sends each
    customer the right offer, or none, and beats both sending everyone one offer and sending
    an offer to everyone. The true expected outcome under every arm is returned alongside the
    observed data, so models and evaluation metrics can be checked against the truth.

    Parameters
    ----------
    n_samples : int, default=10_000
        Number of customers.
    outcome : {"binary", "continuous"}, default="binary"
        ``"binary"`` simulates conversion within 30 days (0 or 1). ``"continuous"``
        simulates the seller's net revenue within 30 days: for buyers, the order value net
        of what the offer costs on that order; for every contacted customer, minus
        ``contact_cost``.
    treatments : sequence of str, default=("discount", "free_shipping", "loyalty_points")
        Offers to include, in column order. Any non-empty subset of the three.
    control_name : str, default="control"
        Label of the arm that gets no offer.
    treatment_shares : sequence of float, optional
        Relative size of each arm, control first. Normalised to sum to one. Defaults to
        equal shares.
    heterogeneity : float, default=1.0
        How much the effect on conversion varies between customers. ``0`` gives every
        customer the same effect, equal to the average effect at ``1``; values above ``1``
        exaggerate the differences.
    effect_scale : float, default=1.0
        Multiplier on the effects on conversion. ``0`` simulates offers that change no one's
        behaviour; ``0.5`` gives a harder, noisier problem closer to typical marketing tests.
    confounding : float, default=0.0
        ``0`` assigns arms at random, as in a randomized experiment. Larger values make
        customers who are likely to buy anyway more likely to be treated, as in a past
        campaign targeted with a response model. ``propensity`` records the probabilities
        used.
    contact_cost : float, optional
        Cost of sending a customer any offer, whether or not they buy. Defaults to
        ``DEFAULT_CONTACT_COST`` ($1.50) for ``outcome="continuous"`` and to ``0`` for
        ``"binary"``, which has no costs. Set ``0`` for free offers.
    n_noise_features : int, default=2
        Number of standard normal features unrelated to the outcome.
    random_state : int, numpy Generator or None, default=None
        Seed or generator for reproducible output.

    Returns
    -------
    UpliftDataset
        Observed ``X``, ``t`` and ``y`` with the ground truth ``mu``, ``tau`` and
        ``propensity``.

    Raises
    ------
    ValueError
        If any argument is out of range, a treatment is unknown or repeated, the control
        name clashes with a treatment, ``treatment_shares`` has the wrong length, or a
        positive ``contact_cost`` is given with ``outcome="binary"``.

    Notes
    -----
    Features: ``tenure_months``, ``is_member``, ``frequency`` (orders in the past year),
    ``recency_days``, ``avg_order_value``, ``discount_affinity`` (share of past orders that
    used a discount), ``channel``, ``region`` and ``noise_*``.

    Baseline conversion is about 13% and rises with frequency and recent activity. Each
    offer lifts conversion only for its own segment, and does nothing for anyone else:

    - ``discount`` helps price-sensitive customers who have lapsed;
    - ``free_shipping`` helps frequent shoppers with small baskets, rural ones most;
    - ``loyalty_points`` helps long-tenure loyalty members;
    - every offer slightly lowers conversion for very recent, heavy buyers.

    Effects are additive on the probability scale. With ``outcome="continuous"`` each offer
    also costs the seller money on every order it applies to, including orders that would
    have happened anyway: the discount gives away 20% of the order, free shipping costs $5
    per order (more than a very small order is worth), and loyalty points cost 5% of the
    order. Add ``contact_cost`` per contacted customer, and an offer loses money on lost
    causes, sure things and customers outside its segment.

    The scenario is designed: the segments and costs are chosen so that the lessons of
    uplift modeling show up clearly, not estimated from any real business.

    Examples
    --------
    >>> from multilift.datasets import make_uplift_data
    >>> data = make_uplift_data(20_000, random_state=0)
    >>> data.X.shape
    (20000, 10)
    >>> sorted(data.t.unique())
    ['control', 'discount', 'free_shipping', 'loyalty_points']
    """
    treatments = tuple(treatments)
    shares = None if treatment_shares is None else tuple(float(s) for s in treatment_shares)
    _check_count("n_samples", n_samples, 1)
    _check_count("n_noise_features", n_noise_features, 0)
    _check_arms(treatments, control_name)
    _check_shares(shares, len(treatments) + 1)
    if outcome not in _OUTCOMES:
        raise ValueError(f"outcome must be one of {_OUTCOMES}, got {outcome!r}")
    if contact_cost is None:
        contact_cost = DEFAULT_CONTACT_COST if outcome == "continuous" else 0.0
    _check_non_negative(
        heterogeneity=float(heterogeneity),
        effect_scale=float(effect_scale),
        confounding=float(confounding),
        contact_cost=float(contact_cost),
    )
    if outcome == "binary" and contact_cost > 0:
        raise ValueError("contact_cost applies only to outcome='continuous'")

    rng = np.random.default_rng(random_state)
    arms = [control_name, *treatments]
    X = _make_features(rng, n_samples, n_noise_features)
    base_logit = _baseline_logit(X)

    prob_matrix = _conversion_probabilities(X, base_logit, treatments, heterogeneity, effect_scale)
    propensity = _propensity(base_logit, len(arms), shares, confounding)
    arm_index = _sample_arms(rng, propensity)
    converted = rng.random(n_samples) < prob_matrix[np.arange(n_samples), arm_index]

    if outcome == "binary":
        mu = pd.DataFrame(prob_matrix, columns=arms)
        y = pd.Series(converted.astype(int), name="converted")
    else:
        expected, revenue = _net_revenue(
            rng,
            X["avg_order_value"].to_numpy(dtype=float),
            prob_matrix,
            converted,
            arm_index,
            treatments,
            float(contact_cost),
        )
        mu = pd.DataFrame(expected, columns=arms)
        y = pd.Series(np.round(revenue, 2), name="net_revenue")

    return UpliftDataset(
        X=X,
        t=pd.Series(np.asarray(arms, dtype=object)[arm_index], name="treatment"),
        y=y,
        mu=mu,
        propensity=pd.DataFrame(propensity, columns=arms),
        outcome=outcome,
    )
