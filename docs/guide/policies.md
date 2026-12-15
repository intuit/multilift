# Policies

A policy turns predicted uplift into a decision for each individual: which treatment to give,
or none. Pipelines have two methods for this, `policy` and `policy_subset`.

```python
from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftRegressorPipeline

data = make_uplift_data(10_000, outcome="continuous", random_state=0)
train, test = data.subset(range(5_000)), data.subset(range(5_000, 10_000))

pipeline = UpliftRegressorPipeline("control", *data.treatment_names, n_estimators=50)
pipeline.fit(train.X, train.t, train.y)
```

## The default policy

`policy` gives each individual the treatment with the highest predicted uplift, if that uplift
is positive, and control otherwise.

```python
decisions = pipeline.policy(test.X)
list(decisions.columns)
```

It returns a DataFrame with a row per individual, in the order of `X`, with a fresh
`RangeIndex`:

- one column per treatment with its predicted uplift;
- `max_uplift`: the highest predicted uplift, or 0 when none is positive;
- `policy`: the chosen treatment, or the control name.

```python
decisions["policy"].value_counts(normalize=True)
```

## A minimum uplift

Treating someone usually costs something that the outcome does not capture: a contact, an
offer's budget, a customer's patience. A `threshold` treats only individuals whose best
predicted uplift is **above** it.

```python
cautious = pipeline.policy(test.X, threshold=2.0)

treated_before = (decisions["policy"] != "control").mean()
treated_now = (cautious["policy"] != "control").mean()
assert treated_now <= treated_before
```

The treatment chosen for those who pass is still the one with the highest uplift.

## A minimum uplift per treatment

Treatments can differ in cost. Pass a dict to give each treatment its own cutoff: a treatment
is eligible for an individual only when its predicted uplift is **at least** its cutoff, and
the policy picks the eligible treatment with the highest uplift. Treatments left out of the
dict have a cutoff of 0.

```python
per_offer = pipeline.policy(test.X, threshold={"discount": 3.0, "free_shipping": 1.0})
per_offer["policy"].value_counts()
```

Unlike a single threshold, per-treatment cutoffs can change *which* treatment someone gets:
when their best treatment misses its cutoff, the next best eligible one is chosen.

## Treating a fixed share

To treat a fixed share of the population, such as the 20% with the highest predicted uplift,
find the uplift at that point and use it as the threshold.
{meth}`~multilift.uplift.eval.UpliftExploreEvaluator.metric_predicted_uplift_at_coverage`
ranks individuals by their best predicted uplift and returns the value at the cutoff.

```python
from multilift.uplift.eval import UpliftExploreEvaluator

evaluator = UpliftExploreEvaluator("control", *data.treatment_names)
cutoff = evaluator.metric_predicted_uplift_at_coverage(
    pipeline.predict(test.X), top_fraction=0.2
)
top_20 = pipeline.policy(test.X, threshold=cutoff)
(top_20["policy"] != "control").mean()
```

Fix the threshold on one set of data and apply it to new individuals, as a deployed policy
would; do not recompute it on every batch.

## Choosing among some treatments

`policy_subset` considers only the treatments at the given positions, for instance when one
offer is no longer available. It accepts the same `threshold` forms.

```python
no_discount = pipeline.policy_subset(test.X, treatment_indices=[1, 2])
no_discount["policy"].value_counts()
```

The positions follow the order of the treatment names given to the pipeline, which is also
the order of `pipeline.treatment_names`.

## Renaming the output

`control_name` and `recipe_names` change the labels in the output, for instance to match the
names a campaign tool expects. `recipe_names` must have one name per treatment considered.

```python
labelled = pipeline.policy(
    test.X,
    control_name="no_offer",
    recipe_names=["offer_a", "offer_b", "offer_c"],
)
sorted(labelled["policy"].unique())
```

`policy_single`, which chose between one treatment and control, is deprecated; use
`policy_subset` with a single position instead.

## Checking a policy

{doc}`evaluation` shows how to estimate what a policy is worth from a randomized test, with a
confidence interval. On simulated data you can also compute its true value:

```python
test.policy_value(decisions["policy"]), test.policy_value(test.optimal_treatment())
```
