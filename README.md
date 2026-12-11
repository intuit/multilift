# multilift

![Python versions](https://img.shields.io/badge/python-3.11_|_3.12_|_3.13_|_3.14_|_3.15-blue?logo=python)
[![CI](https://github.com/intuit/multilift/actions/workflows/ci.yml/badge.svg)](https://github.com/intuit/multilift/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](./LICENSE)

Multi-treatment uplift modeling in Python. `multilift` provides S-Learner and T-Learner
meta-learners for both continuous and binary outcomes, Qini-based evaluation, and
hyperparameter tuning — built on scikit-learn and LightGBM.

Unlike libraries that assume a single treatment arm, `multilift` treats
**multiple simultaneous treatments** as the default case: fit once, then ask which
treatment (if any) to assign to each unit.

## Features

- **Meta-learners** — S-Learner and T-Learner, each in regressor and classifier form
- **Pipelines** — `UpliftRegressorPipeline` / `UpliftClassifierPipeline` wrap
  preprocessing, fitting, prediction, policy assignment, evaluation, SHAP, and
  save/load behind one object
- **Policy assignment** — pick the best treatment per unit, with optional global or
  per-treatment uplift thresholds
- **Evaluation** — Qini curves and AUC, binned uplift, inverse-propensity weighting,
  and separate evaluators for randomized (`explore`) and policy-assigned (`exploit`) data
- **Tuning** — randomized search with Qini or top-decile scoring
- **Synthetic data** — a simulated multi-offer experiment with known true uplift, for
  learning, testing, and checking evaluation metrics against the truth

## Installation

```shell
pip install multilift
```

Requires Python 3.11 or newer.

## Quick Start

### Try it on synthetic data

`make_uplift_data` simulates a marketing test with three offers in which each offer works
for a different kind of customer, and returns the true uplift alongside the observed data.

```python
from multilift.datasets import make_uplift_data

data = make_uplift_data(40_000, random_state=0)
data.X, data.t, data.y   # features, assigned arm, conversion (0/1)
data.tau                 # true uplift of each offer, per customer
data.ate                 # true average effect of each offer

train, test = data.subset(range(20_000)), data.subset(range(20_000, 40_000))
# ... fit a pipeline on train.X, train.t, train.y, then score its policy against the truth
test.policy_value(pipeline.policy(test.X)["policy"])  # true gain per customer
test.policy_value(test.optimal_treatment())           # best achievable gain
```

Use `outcome="continuous"` for the seller's net revenue, where each offer has a cost and
`contact_cost` is charged per contacted customer, so the best policy leaves many customers
alone. Use `heterogeneity=0` for a world where every customer reacts the same way, and
`confounding > 0` to mimic non-randomized, previously targeted data.

[`examples/synthetic_walkthrough.md`](examples/synthetic_walkthrough.md) walks through
fitting and evaluating a model on this data, grading the evaluation against the truth, and
reading a second test in which the model picks the offers.

### Continuous outcomes

```python
from multilift.uplift import UpliftRegressorPipeline

# X: feature DataFrame
# t: treatment assignment per row, e.g. "control" / "treatment_A" / "treatment_B"
# y: continuous outcome

pipeline = UpliftRegressorPipeline(
    "control",       # control group name (first positional arg)
    "treatment_A",   # one or more treatment group names
    "treatment_B",
    model_type="S",  # "S" for S-Learner, "T" for T-Learner
    n_estimators=100,
    learning_rate=0.1,
)
pipeline.fit(X_train, t_train, y_train)

# Per-unit uplift for every treatment
predictions = pipeline.predict(X_test)

# Recommended treatment per unit
policy_df = pipeline.policy(X_test)

# Qini AUC and the underlying curve
qini_auc, qini_df = pipeline.evaluate(X_test, t_test, y_test)

pipeline.plot(X_test, t_test, y_test, name="Qini Curve")
pipeline.plot_uplift_bins(X_test, t_test, y_test, n_bins=10)

pipeline.save("model.joblib", version="1.0.0")
loaded = UpliftRegressorPipeline.load("model.joblib")
```

### Binary outcomes

`UpliftClassifierPipeline` has the same interface; `y` must be binary (0/1).

```python
from multilift.uplift import UpliftClassifierPipeline

pipeline = UpliftClassifierPipeline(
    "control",
    "treatment_A",
    "treatment_B",
    model_type="S",
    n_estimators=100,
)
pipeline.fit(X_train, t_train, y_train)
policy_df = pipeline.policy(X_test)
qini_auc, qini_df = pipeline.evaluate(X_test, t_test, y_test)
```

### Thresholded single-treatment policy

To evaluate one treatment against control and only act above a minimum uplift:

```python
policy_df = pipeline.policy_single(
    X_test,
    treatment_idx=0,   # which treatment to evaluate
    threshold=0.05,    # minimum uplift required to treat
)
```

### Hyperparameter tuning

```python
from multilift.uplift import TLearnerTuner

tuner = TLearnerTuner(
    "control",
    "treatment_A",
    "treatment_B",
    param_grid={
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
    },
)
results = tuner.tune(X_train, t_train, y_train, X_val, t_val, y_val)
best_pipeline = tuner.fit_best(X_train, t_train, y_train)
```

`SLearnerTuner` is the equivalent for S-Learner models.

## API Reference

### Pipelines

| Class | Description |
|-------|-------------|
| `UpliftRegressorPipeline` | End-to-end uplift pipeline for continuous outcomes |
| `UpliftClassifierPipeline` | End-to-end uplift pipeline for binary outcomes |

### Meta-learners (`multilift.uplift.meta`)

| Class | Description |
|-------|-------------|
| `SLearnerRegressor` | Single model with treatment as a feature |
| `TLearnerRegressor` | One model per treatment arm |
| `SLearnerClassifier` | S-Learner for binary outcomes |
| `TLearnerClassifier` | T-Learner for binary outcomes |

### Tuners (`multilift.uplift.tuner`)

| Name | Description |
|------|-------------|
| `SLearnerTuner` / `TLearnerTuner` | Randomized-search hyperparameter tuning |
| `TunerResult` | Container for tuning results |
| `qini_scorer` / `top_decile_scorer` | Built-in scoring functions |

### Evaluation (`multilift.uplift.eval`)

| Name | Description |
|------|-------------|
| `compute_qini` / `compute_qini_auc` | Qini curve and AUC |
| `compute_best_uplift` | Best uplift among treatments, per unit |
| `compute_binned_uplift` | Observed uplift by predicted-uplift bin |
| `compute_ipw` | Inverse-propensity weights |
| `plot_qini_curve` / `plot_uplift_bins` | Plotting helpers |
| `UpliftExploreEvaluator` | Evaluation on randomized data |
| `UpliftExploitEvaluator` | Evaluation on policy-assigned data |

### Datasets (`multilift.datasets`)

| Name | Description |
|------|-------------|
| `make_uplift_data` | Simulated multi-treatment experiment with known ground truth |
| `UpliftDataset` | Observed data plus true outcomes, uplift, and propensities |

### Preprocessing

| Name | Description |
|------|-------------|
| `multilift.preproc.OneHotPreprocessor` | One-hot encoder with fitted-state guard |

## Development

```shell
# Install Poetry, then:
make setup        # poetry lock && poetry install --all-groups

make test         # pytest
make lint         # isort, black, ruff --fix
make docs         # build Sphinx HTML into docs/_build
```

Coverage:

```shell
poetry run pytest --cov=multilift.uplift --cov-report=term
```

Use a broad `--cov` target such as `multilift.uplift`. Narrow targets like
`--cov=multilift.uplift.classifier` trigger a `TypeError` from coverage's interaction with
numpy/pandas.

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md).

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
