# Interpretation

`shap` explains a pipeline's predicted uplift with
[SHAP values](https://shap.readthedocs.io/): for each individual and treatment, how much each
feature pushes the predicted uplift up or down. It uses the fitted tree models directly, with no
surrogate model.

```python
from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftRegressorPipeline

data = make_uplift_data(10_000, outcome="continuous", random_state=0)
pipeline = UpliftRegressorPipeline(
    "control", *data.treatment_names, model_type="T", n_estimators=100
)
pipeline.fit(data.X, data.t, data.y)
```

## SHAP values and plots

`shap` returns a dict with one array per treatment, of shape `(rows, features)`, and draws a
SHAP beeswarm plot per treatment. A sample of a few hundred to a few thousand rows is usually
enough and much faster than the full data.

```python
sample = data.X.sample(1_000, random_state=0)
values = pipeline.shap(sample)

sorted(values)
```

The columns follow the features after preprocessing, so one-hot encoded columns appear
separately:

```python
features = pipeline.get_feature_names(raw=False)
assert values["discount"].shape == (len(sample), len(features))
```

To rank features by their overall influence on a treatment's uplift:

```python
import pandas as pd

importance = pd.DataFrame(
    {name: abs(v).mean(axis=0) for name, v in values.items()}, index=features
)
importance.sort_values("discount", ascending=False).head()
```

## Plot options

Keyword arguments go to the plotting step:

- `max_display`: the number of features shown (default 15);
- `show=False`: draw without showing, for scripts or to adjust the figures first;
- `save_dir`: a directory to save one PNG per treatment, named `shap_<treatment>.png`;
- any other argument is passed to `shap.plots.beeswarm`.

```python
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    pipeline.shap(sample, max_display=8, show=False, save_dir=tmp)
    saved = sorted(path.name for path in Path(tmp).iterdir())

saved
```

## How the values are computed

- **T-learner**: the treatment model's SHAP values minus the control model's.
- **S-learner**: the treatment's model is explained with the treatment indicator set to 1 and
  to 0, and the two are subtracted; the indicator itself is left out.

For the regressor pipeline the values are in the outcome's units, and for each individual they
add up, plus a constant, to the predicted uplift.

For the classifier pipeline they explain the difference in **log-odds** between treatment and
control, the scale the tree models work on, not the difference in probability that `predict`
returns. Features that matter on one scale matter on the other, so the ranking is still
useful, but the values do not add up to the predicted uplift.

## Reading the plots with care

SHAP explains the model, not the world. A feature that drives predicted uplift is one the model
relies on; whether changing it would change anyone's response is a separate, causal question.
Check that the drivers make sense against what you know about the treatments, and against the
actual uplift by bin in {doc}`evaluation`.
