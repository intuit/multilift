# multilift

![Python versions](https://img.shields.io/badge/python-3.11_|_3.12_|_3.13_|_3.14_|_3.15-blue?logo=python)
[![CI](https://github.com/intuit/multilift/actions/workflows/ci.yml/badge.svg)](https://github.com/intuit/multilift/actions/workflows/ci.yml)
[![Docs](https://github.com/intuit/multilift/actions/workflows/docs.yml/badge.svg)](https://intuit.github.io/multilift/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](https://github.com/intuit/multilift/blob/main/LICENSE)

Multi-treatment uplift modeling in Python. `multilift` provides S-Learner and T-Learner
meta-learners for both continuous and binary outcomes, Qini-based evaluation, and
hyperparameter tuning, built on scikit-learn and LightGBM.

Unlike libraries that assume a single treatment arm, `multilift` treats
**multiple simultaneous treatments** as the default case: fit once, then ask which
treatment (if any) to assign to each unit.

**Documentation: <https://intuit.github.io/multilift/>**

## Features

- **Meta-learners**: S-Learner and T-Learner, each in regressor and classifier form
- **Pipelines**: `UpliftRegressorPipeline` / `UpliftClassifierPipeline` wrap
  preprocessing, fitting, prediction, policy assignment, evaluation, SHAP, and
  save/load behind one object
- **Policy assignment**: pick the best treatment per unit, with optional global or
  per-treatment uplift thresholds
- **Evaluation**: Qini curves and AUC, uplift by bin, business value with confidence
  intervals, permutation tests, and separate evaluators for randomized (`explore`) and
  policy-assigned (`exploit`) data
- **Tuning**: randomized search scored on uplift, with Qini or top-decile scoring
- **Synthetic data**: a simulated multi-offer experiment with known true uplift, for
  learning, testing, and checking evaluation metrics against the truth

## Installation

```shell
pip install multilift
```

Requires Python 3.11 or newer.

## Quick start

`make_uplift_data` simulates a marketing test in which customers got no offer or one of three
offers, and returns the true uplift alongside the observed data.

```python
from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftClassifierPipeline

data = make_uplift_data(40_000, random_state=0)
train, test = data.subset(range(20_000)), data.subset(range(20_000, 40_000))

# Control first, then the treatments; extra keyword arguments go to LightGBM
pipeline = UpliftClassifierPipeline("control", *data.treatment_names, n_estimators=100)
pipeline.fit(train.X, train.t, train.y)

uplift = pipeline.predict(test.X)                  # predicted uplift, one column per offer
policy = pipeline.policy(test.X)["policy"]         # best offer per customer, or "control"
qini_auc, _ = pipeline.evaluate(test.X, test.t, test.y)

# Simulated data knows the truth: the policy's true gain per customer, and the best possible
test.policy_value(policy), test.policy_value(test.optimal_treatment())
```

For continuous outcomes such as revenue, use `UpliftRegressorPipeline`, which has the same
interface.

## Learn more

- [Quickstart](https://intuit.github.io/multilift/quickstart.html)
- [User guide](https://intuit.github.io/multilift/guide/index.html): concepts, learners,
  policies and thresholds, evaluation, SHAP, tuning, and saving models
- [Walkthrough notebook](https://intuit.github.io/multilift/examples/synthetic_walkthrough.html):
  fit and evaluate a model, then grade the evaluation against the truth
- [API reference](https://intuit.github.io/multilift/api/index.html)

## Talk

*Evaluating uplift models with multilift*, PyData Global 2026
([slides](https://github.com/intuit/multilift/blob/main/talks/multilift.pdf))

<a href="https://www.youtube.com/watch?v=vpVRWkcVLLk">
  <img src="https://img.youtube.com/vi/vpVRWkcVLLk/maxresdefault.jpg"
       alt="Evaluating uplift models with multilift, PyData Global 2026" width="560">
</a>

## Contributing

Contributions are welcome. See
[CONTRIBUTING.md](https://github.com/intuit/multilift/blob/main/CONTRIBUTING.md) for the
development setup and guidelines, and the
[roadmap](https://github.com/intuit/multilift/blob/main/ROADMAP.md) for planned work.

## License

Apache License 2.0. See
[LICENSE](https://github.com/intuit/multilift/blob/main/LICENSE).
