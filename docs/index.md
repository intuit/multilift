# multilift

Multi-treatment uplift modeling in Python, built on scikit-learn and LightGBM.

An uplift model predicts how much an action changes an outcome for each individual, so you can
decide who to act on. `multilift` treats **several treatments at once** as the normal case:
fit one model on a randomized test with any number of arms, then ask which treatment, if any,
each customer should get.

- **Meta-learners**: S-learner and T-learner, for continuous and binary outcomes.
- **Pipelines** that wrap preprocessing, fitting, prediction, policy, evaluation, SHAP and
  save/load in one object.
- **Policies** that pick the best treatment per unit, with global or per-treatment thresholds.
- **Evaluation** with Qini curves, uplift by bin, business value with confidence intervals and
  permutation tests, for randomized tests and for tests of a deployed policy.
- **Tuning** by randomized search, scored on uplift.
- **Synthetic data** with known true uplift, to learn the library and check results against
  the truth.

```python
from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftClassifierPipeline

data = make_uplift_data(20_000, random_state=0)
train, test = data.subset(range(10_000)), data.subset(range(10_000, 20_000))

pipeline = UpliftClassifierPipeline("control", *data.treatment_names, n_estimators=50)
pipeline.fit(train.X, train.t, train.y)
pipeline.policy(test.X)["policy"].value_counts()
```

New here? Start with {doc}`installation` and the {doc}`quickstart`, then read the
{doc}`user guide <guide/index>`.

<details class="talk">
<summary>Watch the PyData Global 2026 talk</summary>
<div class="talk-video">
<iframe src="https://www.youtube-nocookie.com/embed/vpVRWkcVLLk" title="Evaluating uplift models with multilift, PyData Global 2026" loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" referrerpolicy="strict-origin-when-cross-origin"></iframe>
</div>
<p><a href="https://github.com/intuit/multilift/blob/main/talks/multilift.pdf">Slides (PDF)</a></p>
</details>

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
```

```{toctree}
:hidden:
:caption: User guide

guide/index
guide/concepts
guide/pipelines
guide/learners
guide/policies
guide/evaluation
guide/interpretation
guide/tuning
guide/persistence
```

```{toctree}
:hidden:
:caption: Examples

examples/synthetic_walkthrough
```

```{toctree}
:hidden:
:caption: Reference

api/index
changelog
Contributing <https://github.com/intuit/multilift/blob/main/CONTRIBUTING.md>
GitHub <https://github.com/intuit/multilift>
```
