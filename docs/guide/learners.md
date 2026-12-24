# Learners and parameters

A pipeline fits LightGBM models, by default, inside an S- or T-learner (see {doc}`concepts`).
This page shows how to choose between them, set LightGBM's parameters and use other base models.

```python
from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftClassifierPipeline, UpliftRegressorPipeline

data = make_uplift_data(10_000, outcome="continuous", random_state=0)
train, test = data.subset(range(5_000)), data.subset(range(5_000, 10_000))
```

## Choosing the meta-learner

`model_type="S"` (the default) fits an S-learner and `model_type="T"` a T-learner.

```python
s_learner = UpliftRegressorPipeline("control", *data.treatment_names, n_estimators=50)
t_learner = UpliftRegressorPipeline(
    "control", *data.treatment_names, model_type="T", n_estimators=50
)
s_learner.fit(train.X, train.t, train.y)
t_learner.fit(train.X, train.t, train.y)

s_auc, _ = s_learner.evaluate(test.X, test.t, test.y)
t_auc, _ = t_learner.evaluate(test.X, test.t, test.y)
```

Compare candidates on held-out data, as above, rather than on the data they were fitted on.

## LightGBM parameters

Keyword arguments that the pipeline does not use itself are passed to every LightGBM model:
[`LGBMRegressor`](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRegressor.html)
for the regressor pipeline,
[`LGBMClassifier`](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html)
for the classifier pipeline.

```python
pipeline = UpliftRegressorPipeline(
    "control",
    *data.treatment_names,
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=50,
)
```

The fitted models are on `pipeline.model`, a learner from {mod}`multilift.uplift.meta`.

## Separate parameters per arm (T-learner)

A T-learner fits a control model and one model per treatment, and each can have its own
parameters. Arms often differ in size, and the right amount of regularization differs with
them.

- `control_learner_params`: parameters for the control model.
- `treatment_learner_params`: either one dict of parameters shared by every treatment model,
  or a dict keyed by treatment name, with a dict of parameters for each.

```python
pipeline = UpliftRegressorPipeline(
    "control",
    *data.treatment_names,
    model_type="T",
    control_learner_params={"n_estimators": 200, "learning_rate": 0.05},
    treatment_learner_params={"n_estimators": 100, "learning_rate": 0.05},
)
pipeline.fit(train.X, train.t, train.y)
```

```python
pipeline = UpliftRegressorPipeline(
    "control",
    *data.treatment_names,
    model_type="T",
    control_learner_params={"n_estimators": 200},
    treatment_learner_params={
        "discount": {"n_estimators": 100, "num_leaves": 15},
        "free_shipping": {"n_estimators": 150},
        "loyalty_points": {"n_estimators": 100},
    },
)
pipeline.fit(train.X, train.t, train.y)
{name: model.n_estimators for name, model in pipeline.model.models_t.items()}
```

:::{note}
Once you pass `control_learner_params` or `treatment_learner_params`, other LightGBM keyword
arguments are not used, and a model without parameters of its own gets LightGBM's defaults.
Give every parameter inside these dicts. A per-treatment dict must have an entry for every
treatment.
:::

{class}`~multilift.uplift.TLearnerTuner` searches over these per-arm parameters for you; see
{doc}`tuning`.

## Binary outcomes

{class}`~multilift.uplift.UpliftClassifierPipeline` works the same way with LightGBM
classifiers. Its learners predict the probability of the outcome under each arm, so the uplift
is a difference in probabilities.

```python
conversion = make_uplift_data(10_000, random_state=0)
classifier = UpliftClassifierPipeline(
    "control", *conversion.treatment_names, model_type="T", n_estimators=50
)
classifier.fit(conversion.X, conversion.t, conversion.y)
uplift = classifier.predict(conversion.X)
assert uplift.abs().to_numpy().max() <= 1
```

## Other base models

Pass a scikit-learn estimator as `learner` to use it instead of LightGBM. The pipeline clones
it for every model, and policy, evaluation and save/load work as before.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ridge = UpliftRegressorPipeline(
    "control", *data.treatment_names, model_type="T", learner=Ridge()
)
ridge.fit(train.X, train.t, train.y)

mixed = UpliftRegressorPipeline(
    "control",
    *data.treatment_names,
    model_type="T",
    control_learner=HistGradientBoostingRegressor(max_iter=50),
    treatment_learners=Ridge(),
)
mixed.fit(train.X, train.t, train.y)
```

- {class}`~multilift.uplift.UpliftClassifierPipeline` needs classifiers with `predict_proba`.
- `control_learner` and `treatment_learners` need `model_type="T"`. A dict for
  `treatment_learners` is keyed by treatment name.
- LightGBM keyword arguments cannot be combined with custom learners: set parameters,
  including `random_state`, on the estimators.
- The estimator must accept the preprocessed features. Unlike LightGBM, many estimators do
  not accept missing values.
- A linear model in an S-learner has no interaction between the treatment indicator and the
  features, so it predicts the same uplift for every row. Use a T-learner with linear models.
- `shap` needs tree models that `shap.TreeExplainer` supports, and raises `TypeError`
  otherwise.
- {class}`~multilift.uplift.SLearnerTuner` and {class}`~multilift.uplift.TLearnerTuner` search
  LightGBM parameters only.

For your own preprocessing, use the meta-learners in {mod}`multilift.uplift.meta` directly;
there is an example at the end of {doc}`concepts`.
