# Quickstart

This page fits a model, asks it which offer each customer should get, and checks how good that
choice is. It uses {func}`~multilift.datasets.make_uplift_data`, a simulated marketing test in
which customers got no offer (`"control"`), a discount, free shipping or loyalty points.

## The data

An uplift model learns from a randomized test: each row is one individual, with their
features `X`, the arm they were assigned `t` and the outcome observed afterwards `y`.

```python
from multilift.datasets import make_uplift_data

data = make_uplift_data(20_000, random_state=0)

data.X.head()        # features: tenure, order frequency, channel, region, ...
data.t.value_counts()  # the arm each customer got
data.y.mean()        # outcome: converted within 30 days (0 or 1)
```

Split it into a part to fit on and a part to evaluate on. `subset` keeps the ground truth that
comes with simulated data lined up with the rows.

```python
train = data.subset(range(10_000))
test = data.subset(range(10_000, 20_000))
```

## Fit a model

The outcome is binary, so use {class}`~multilift.uplift.UpliftClassifierPipeline`. Pass the
control arm's name first, then the treatment names. Extra keyword arguments go to LightGBM.

```python
from multilift.uplift import UpliftClassifierPipeline

pipeline = UpliftClassifierPipeline(
    "control",
    "discount",
    "free_shipping",
    "loyalty_points",
    n_estimators=50,
)
pipeline.fit(train.X, train.t, train.y)
```

## Predict uplift

`predict` returns one column per treatment: the predicted change in the chance of converting
if that customer gets that treatment instead of nothing.

```python
uplift = pipeline.predict(test.X)
assert list(uplift.columns) == ["discount", "free_shipping", "loyalty_points"]
uplift.head()
```

## Decide who gets what

`policy` picks, for each customer, the treatment with the highest predicted uplift, or control
when no treatment is predicted to help.

```python
decisions = pipeline.policy(test.X)
decisions["policy"].value_counts()
```

## Check the result

On real data you only have the test's outcomes, so you estimate how well the model ranks
customers with a Qini curve; a positive Qini AUC means the model does better than random
targeting.

```python
qini_auc, qini_curve = pipeline.evaluate(test.X, test.t, test.y)
assert qini_auc > 0
```

Simulated data also knows every customer's true uplift, so here you can grade the policy
directly: its true gain per customer, next to the best gain possible.

```python
model_gain = test.policy_value(decisions["policy"])
best_gain = test.policy_value(test.optimal_treatment())
assert 0 < model_gain < best_gain
```

## Continuous outcomes

For an outcome such as revenue, use {class}`~multilift.uplift.UpliftRegressorPipeline`, which
has the same interface. In the simulated revenue data each offer has a cost, so the best
policy leaves many customers alone.

```python
from multilift.uplift import UpliftRegressorPipeline

revenue = make_uplift_data(20_000, outcome="continuous", random_state=0)
rev_train = revenue.subset(range(10_000))
rev_test = revenue.subset(range(10_000, 20_000))

regressor = UpliftRegressorPipeline("control", *revenue.treatment_names, n_estimators=50)
regressor.fit(rev_train.X, rev_train.t, rev_train.y)
regressor.policy(rev_test.X)["policy"].value_counts()
```

## Next steps

- {doc}`guide/concepts` explains uplift, multiple treatments, and the S- and T-learners.
- {doc}`guide/policies` covers thresholds and restricting the choice to some treatments.
- {doc}`guide/evaluation` goes beyond the Qini AUC.
- {doc}`examples/synthetic_walkthrough` evaluates a model end to end and grades the
  evaluation against the truth.
