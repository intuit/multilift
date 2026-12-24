# Evaluation

Uplift is never observed for an individual, so a model cannot be scored row by row as a
classifier can. It is evaluated on groups instead: among the individuals it ranks highest, did
those who were treated do better than those who were not? This needs held-out data from a
randomized test.

`multilift` evaluates two kinds of test:

- **Explore**: arms were assigned at random, as in the test the model was trained on. Use
  {class}`~multilift.uplift.eval.UpliftExploreEvaluator`, or the pipeline's shortcuts.
- **Exploit**: individuals were assigned at random to *recipes*, such as "the model decides"
  and "no one is treated", and the model's recipe then picked their treatment. This is how a
  deployed policy is tested. Use {class}`~multilift.uplift.eval.UpliftExploitEvaluator`.

The examples on this page use revenue, so values are in dollars.

```python
from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftRegressorPipeline

data = make_uplift_data(20_000, outcome="continuous", random_state=0)
train, test = data.subset(range(10_000)), data.subset(range(10_000, 20_000))

pipeline = UpliftRegressorPipeline(
    "control", *data.treatment_names, model_type="T", n_estimators=100, learning_rate=0.05
)
pipeline.fit(train.X, train.t, train.y)
tau = pipeline.predict(test.X).to_numpy()
```

## Qini curve

The Qini curve sorts individuals by their best predicted uplift and, moving down the list,
tracks the treated arms' total outcome minus the control arm's, with each arm weighted by the
inverse of its share. Random targeting gives a straight line; a model that ranks well rises
above it. The Qini AUC is the area between the two.

```python
qini_auc, qini = pipeline.evaluate(test.X, test.t, test.y)
list(qini.columns)
```

`qini` has one row per individual, in ranked order: `pop_frac` (share of the population
covered so far), `uplift` (the curve), `random_targeting` and `qini` (their difference). A
positive AUC means better than random. Its scale depends on the outcome and the number of
rows, so use it to compare models on the same data, not across datasets.

{func}`~multilift.uplift.eval.compute_qini` computes the same from any predicted uplift:

```python
from multilift.uplift import compute_qini

auc, _ = compute_qini(tau, test.t, test.y, "control", *data.treatment_names)
assert auc == qini_auc
```

## Uplift by bin

A more direct check: split individuals into bins of predicted uplift and, within each bin,
compare those who got their recommended treatment with those in control. Since arms were
random, this is an unbiased estimate of each bin's actual uplift. It should fall from the
first bin to the last.

```python
ax = pipeline.plot(test.X, test.t, test.y, name="Actual uplift by bin")
```

`plot` draws {meth}`~multilift.uplift.eval.UpliftExploreEvaluator.plot_binned_actual_uplift`
for the pipeline's own predictions. `plot_uplift_bins` draws a simpler version that compares
all treated individuals with control in each bin.

## The explore evaluator

{class}`~multilift.uplift.eval.UpliftExploreEvaluator` takes the arm names and a number of
bins, and then works on `t`, `y` and the predicted uplift `tau` from any model.

```python
from multilift.uplift.eval import UpliftExploreEvaluator

evaluator = UpliftExploreEvaluator("control", *data.treatment_names, n_bins=10)
```

### What the model predicts

Before looking at any outcome: how predicted uplift is spread, and which treatment the model
recommends in each bin. A mix that changes from bin to bin is what makes several treatments
worth having.

```python
evaluator.plot_predicted_uplift(tau)
evaluator.plot_binned_treatment_mix(tau)
mix = evaluator.compute_binned_treatment_mix(tau)
```

### Actual uplift by bin, with intervals

```python
binned, binned_se = evaluator.compute_binned_actual_uplift(test.t, test.y, tau, return_se=True)
binned[["bin", "combined_uplift"]]
```

With several treatments, `uplift_<treatment>` is the actual uplift in the bin among those
recommended that treatment, and `combined_uplift` averages them, weighted by how many were
recommended each one. The plot shows the same with confidence intervals:

```python
ax = evaluator.plot_binned_actual_uplift(test.t, test.y, tau, show_ci=True)
```

### Calibration

A calibration check bins individuals by their predicted uplift for each treatment and compares
the mean prediction with the observed uplift (treated minus control) in that bin. Points close
to the diagonal mean the predictions match what happened.

```python
calibration = evaluator.compute_calibration(test.t, test.y, tau)
ax = evaluator.plot_calibration(test.t, test.y, tau, show=False)
```

### Cumulative gain

The estimated total gain from treating the top bins first. It should rise steeply, then flatten
and fall once the remaining individuals are better left alone.

```python
evaluator.plot_cumulative_gain_curve(test.t, test.y, tau)
gain = evaluator.compute_cumulative_gain_table(test.t, test.y, tau)
```

### What the policy is worth

Three estimates, per individual in the test, each with a 95% interval:

```python
# The model's policy as `pipeline.policy` applies it: treat when the best uplift is positive.
value, low, high = evaluator.metric_ate_optimal_policy(
    test.t, test.y, tau, threshold=0.0, return_ci=True
)

# Treat the top 30% by predicted uplift; the value is per individual treated.
top_value, top_low, top_high = evaluator.metric_avg_value_at_coverage(
    test.t, test.y, tau, top_fraction=0.3, return_ci=True
)

# The peak of the cumulative gain curve and the share treated there.
peak, coverage, peak_low, peak_high = evaluator.metric_max_business_value(
    test.t, test.y, tau, return_ci=True
)
```

The peak is chosen on the same data it is measured on, so it is optimistic. To report what a
policy is worth, fix the policy first, for instance with a threshold, and estimate that.
Without `threshold`, `metric_ate_optimal_policy` gives every individual their top treatment,
even where it is predicted to lose.

To compare with simple rules: the estimated effect of giving everyone the same treatment is the
difference in means.

```python
means = test.y.groupby(test.t).mean()
everyone_gets = means.drop("control") - means["control"]
```

### Could it be luck?

{meth}`~multilift.uplift.eval.UpliftExploreEvaluator.permutation_test` shuffles the arm labels,
keeping the predictions, and recomputes a metric each time. If shuffles often match the
observed value, the model's apparent value may be noise.

```python
observed, shuffled = evaluator.permutation_test(test.t, test.y, tau, n_permutations=50)
share_as_good = sum(value >= observed for value in shuffled) / len(shuffled)
```

Use more permutations, such as the default 1,000, for a reported result.

### More diagnostics

The evaluator has more methods, all listed in the {doc}`API reference <../api/evaluation>`,
including: `plot_uplift_distribution`, `describe_average_customer` (the average features of
those recommended each treatment), `analyze_subgroup_performance`, `validate_uplift_predictions`
(predicted against actual uplift by bin), and `compare_model_overlap`,
`compare_treatment_recommendations`, `compare_rank_correlation` and
`compare_feature_importance` to compare two models.

## Evaluating a deployed policy

The usual next step after an explore test is a second test of the policy itself: new
individuals are split at random between recipes, and each recipe decides who gets what. Here,
half get no offer, and half get what the model's policy says.

The simulated data assigns arms at random, so a recipe can be simulated by keeping the
individuals whose random arm happens to match what the recipe would have sent them.

```python
import numpy as np
import pandas as pd

new = make_uplift_data(40_000, outcome="continuous", random_state=1)
new_tau = pipeline.predict(new.X).to_numpy()

recipe = pd.Series(
    np.random.default_rng(0).choice(["no offer", "model"], len(new.y)), index=new.X.index
)
sends = pd.Series("control", index=new.X.index)
model_sends = pipeline.policy(new.X)["policy"].set_axis(new.X.index)
sends[recipe == "model"] = model_sends[recipe == "model"]
kept = new.t == sends
```

{class}`~multilift.uplift.eval.UpliftExploitEvaluator` compares one recipe with the no-offer
recipe within bins of predicted uplift. It takes the recipe of each individual instead of
their arm.

```python
from multilift.uplift.eval import UpliftExploitEvaluator

exploit = UpliftExploitEvaluator("no offer", "model", n_bins=10)
ax = exploit.plot_binned_actual_uplift(recipe[kept], new.y[kept], new_tau[kept])
```

Where the model sends nothing, both recipes treat no one, so bars there should be near zero.
With a threshold, pass it as `rollout_threshold` to mark where the policy stops treating.

```python
exploit.plot_binned_deployment_mix(new_tau, rollout_threshold=0.0)
```

The recipe's overall value is the difference in means between the two recipes:

```python
in_test = new.y[kept]
lift = in_test[recipe[kept] == "model"].mean() - in_test[recipe[kept] == "no offer"].mean()
```

## Checking against the truth

Simulated data knows every individual's true uplift, so you can check any estimate on this page
against it. {meth}`~multilift.datasets.UpliftDataset.policy_value` gives a policy's true value
per individual:

```python
true_value = test.policy_value(pipeline.policy(test.X)["policy"])
```

The {doc}`walkthrough <../examples/synthetic_walkthrough>` does this for every estimate above,
on several seeds.
