# Tuning

{class}`~multilift.uplift.SLearnerTuner` and {class}`~multilift.uplift.TLearnerTuner` search
LightGBM hyperparameters at random and score each candidate on **uplift** in held-out data,
not on how well it predicts the outcome. A model that predicts the outcome well can still rank
uplift poorly.

## Data for tuning

Tuning needs three parts of the data: one to fit each candidate on, one to score it on, and a
final test set that tuning never sees, to report the chosen model's performance honestly.

```python
from multilift.datasets import make_uplift_data

data = make_uplift_data(30_000, outcome="continuous", random_state=0)
fit_part = data.subset(range(10_000))
val_part = data.subset(range(10_000, 20_000))
test = data.subset(range(20_000, 30_000))
```

## S-learner

```python
from multilift.uplift import SLearnerTuner

tuner = SLearnerTuner("control", list(data.treatment_names))
result = tuner.tune(
    fit_part.X, fit_part.t, fit_part.y,
    val_part.X, val_part.t, val_part.y,
    param_grid={
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [15, 31],
    },
    n_iter=3,
)
result.best_params, result.best_score
```

`tune` samples `n_iter` combinations from `param_grid` (without it, from a broad default grid)
and returns a {class}`~multilift.uplift.TunerResult`. A candidate that fails to train is logged
and scored as `-inf`.

Then fit the best candidate. Fitting on the fitting and validation parts together uses all the
data that tuning was allowed to see:

```python
tuning_data = data.subset(range(20_000))
best = tuner.fit_best(tuning_data.X, tuning_data.t, tuning_data.y)
qini_auc, _ = best.evaluate(test.X, test.t, test.y)
```

## T-learner

{class}`~multilift.uplift.TLearnerTuner` always samples the control model's parameters and the
treatment models' parameters separately, so the best model can regularize them differently.

```python
from multilift.uplift import TLearnerTuner

t_tuner = TLearnerTuner("control", list(data.treatment_names))
t_result = t_tuner.tune(
    fit_part.X, fit_part.t, fit_part.y,
    val_part.X, val_part.t, val_part.y,
    control_param_grid={"n_estimators": [50, 100], "num_leaves": [15, 31]},
    treatment_param_grid={"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
    n_iter=3,
)
sorted(t_result.best_params)
```

- `param_grid` gives one grid for both kinds of model, still sampled separately for each;
  `control_param_grid` and `treatment_param_grid` give them grids of their own.
- `independent_treatments=True` also samples each treatment model's parameters separately,
  instead of sharing one set across all treatments.
- `scoring_treatment_names` scores candidates on some treatments only, using the validation
  rows in those arms and control.

The best parameters are in the form the pipeline takes (see {doc}`learners`), so they can be
passed on directly:

```python
from multilift.uplift import UpliftRegressorPipeline

pipeline = UpliftRegressorPipeline(
    "control", *data.treatment_names, model_type="T", **t_result.best_params
)
```

## Scoring

`scoring` sets how candidates are compared:

- `"top_decile"` (default): the actual uplift, in the validation data, among the 10% with the
  highest predicted uplift; suited to campaigns that treat a small share.
- `"qini"`: the Qini AUC, which rewards a good ranking over the whole population.
- a function `(tau, t, y, control_name, treatment_names) -> float`, where higher is better.

```python
from multilift.uplift.eval import UpliftExploreEvaluator


def top_30_percent(tau, t, y, control_name, treatment_names):
    evaluator = UpliftExploreEvaluator(control_name, *treatment_names)
    return evaluator.metric_avg_value_at_coverage(t, y, tau, top_fraction=0.3)


custom = SLearnerTuner("control", list(data.treatment_names), scoring=top_30_percent)
```

## Results

```python
table = result.to_dataframe()  # one row per candidate, best first
top = result.top_n(2)          # the best candidates as dicts
runner_up = tuner.fit_model_at_index(
    1, tuning_data.X, tuning_data.t, tuning_data.y
)
```

`fit_model_at_index(i)` fits the candidate ranked `i` among the top five, which helps when the
best candidates score about the same and you prefer, say, a smaller model.

A tuner can be saved after `tune` and loaded later to fit the best candidates:

```python
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    path = tuner.save(Path(tmp) / "tuner.joblib")
    reloaded = SLearnerTuner.load(path)

assert reloaded.tuner_result.best_params == result.best_params
```

## Binary outcomes

The tuners fit {class}`~multilift.uplift.UpliftRegressorPipeline` candidates, and `fit_best`
returns one. With a 0/1 outcome these predict differences in the probability of the outcome,
estimated by regression. To use the classifier pipeline instead, pass the best parameters to
it:

```python
from multilift.uplift import UpliftClassifierPipeline

conversion = make_uplift_data(10_000, random_state=0)
c_fit, c_val = conversion.subset(range(5_000)), conversion.subset(range(5_000, 10_000))
c_result = SLearnerTuner("control", list(conversion.treatment_names)).tune(
    c_fit.X, c_fit.t, c_fit.y,
    c_val.X, c_val.t, c_val.y,
    param_grid={"n_estimators": [50, 100], "num_leaves": [15, 31]},
    n_iter=2,
)
classifier = UpliftClassifierPipeline(
    "control", *conversion.treatment_names, **c_result.best_params
).fit(conversion.X, conversion.t, conversion.y)
```

The parameters were chosen for regression models, so check the classifier on held-out data
before relying on them.
