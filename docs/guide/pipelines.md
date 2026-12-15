# Pipelines

{class}`~multilift.uplift.UpliftRegressorPipeline` (continuous outcomes) and
{class}`~multilift.uplift.UpliftClassifierPipeline` (binary outcomes) have the same interface.
Everything on this page applies to both.

## Input data

`fit` takes three objects with one row per individual, in the same order:

- `X`: a pandas DataFrame of features.
- `t`: a pandas Series with the name of the arm each row was assigned.
- `y`: a pandas Series with the outcome. For the classifier it must be 0/1.

```python
from multilift.datasets import make_uplift_data

data = make_uplift_data(10_000, outcome="continuous", random_state=0)
train, test = data.subset(range(5_000)), data.subset(range(5_000, 10_000))

train.X.dtypes
```

## Naming the arms

The first argument is the control arm's name, followed by the treatment names. Every name must
appear in `t`.

```python
from multilift.uplift import UpliftRegressorPipeline

pipeline = UpliftRegressorPipeline(
    "control",
    "discount",
    "free_shipping",
    "loyalty_points",
    n_estimators=50,
)
```

:::{important}
List the treatments in sorted (alphabetical) order. The learners order their outputs by sorted
treatment name, while the pipeline labels the output columns in the order given here, so
another order mislabels the predictions. `sorted(...)` or the dataset's `treatment_names`
(already sorted) are safe choices.
:::

## Preprocessing

The pipeline prepares `X` with a {class}`~multilift.preproc.OneHotPreprocessor`, fitted on the
training data:

- numeric columns are used as they are, and missing values are left for LightGBM to handle;
- `object`, `string` and `category` columns are one-hot encoded, dropping the first level;
  a missing value becomes its own level, and a level not seen in training encodes as all
  zeros;
- columns not seen in training are ignored at prediction time; a missing training column is an
  error.

Choose the columns with `keep_cols` or `drop_cols`:

```python
pipeline = UpliftRegressorPipeline(
    "control",
    *data.treatment_names,
    drop_cols=["noise_1", "noise_2"],
    n_estimators=50,
)
pipeline.fit(train.X, train.t, train.y)
pipeline.get_feature_names()            # the input columns used
pipeline.get_feature_names(raw=False)   # the columns after one-hot encoding
```

To reuse a preprocessor fitted elsewhere, pass it as `preprocessor=`; a fitted one is used as
is.

## Fitting and predicting

`fit` returns the pipeline, so calls can be chained. `predict` returns a DataFrame with one
column per treatment, holding each individual's predicted uplift for that treatment.

```python
uplift = pipeline.predict(test.X)
uplift.describe()
```

Select treatments by position with `treatment_idx` or `treatment_indices`:

```python
pipeline.predict(test.X, treatment_idx=0).columns.tolist()
```

```python
pipeline.predict(test.X, treatment_indices=[0, 2]).columns.tolist()
```

Calling `predict`, `policy` or `evaluate` before `fit` raises
{class}`~multilift.exceptions.ModelNotFittedError`.

## Reproducibility

`random_seed` (default 42) seeds LightGBM; a `random_state` passed as a LightGBM parameter is
ignored in favour of it, with a warning. LightGBM's `verbosity` is set by `lbm_verbosity`
(default -1, silent).

## What next

- {doc}`learners`: S- or T-learner, and LightGBM parameters.
- {doc}`policies`: turn the predictions into decisions.
- {doc}`evaluation`: check the predictions on held-out data.
