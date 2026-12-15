# Saving and loading

A fitted pipeline can be saved to one file and loaded elsewhere to score new data. The file holds
the fitted preprocessor and models along with the pipeline's settings.

```python
import tempfile
from pathlib import Path

from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftRegressorPipeline

data = make_uplift_data(5_000, outcome="continuous", random_state=0)
pipeline = UpliftRegressorPipeline("control", *data.treatment_names, n_estimators=50)
pipeline.fit(data.X, data.t, data.y)

folder = Path(tempfile.mkdtemp())
```

## Save

`save` needs a path and a `version`, a label of your choice for this model, such as a release
number or a date. It returns the path written.

```python
path = pipeline.save(folder / "offers_model", version="2026-12-01")
path.name
```

- A path without an extension gets `.joblib`.
- Missing parent folders are created.
- `compress` sets the [joblib](https://joblib.readthedocs.io/) compression level, from 0 (or
  `False`, none) to 9; the default is 3. Higher levels make smaller files that are slower to
  save and load.

## Load

`load` is a class method of the same pipeline class:

```python
loaded = UpliftRegressorPipeline.load(path)
loaded.version
```

The loaded pipeline predicts exactly as the saved one did:

```python
assert loaded.predict(data.X).equals(pipeline.predict(data.X))
```

For a saved classifier pipeline, use
{meth}`UpliftClassifierPipeline.load <multilift.uplift.UpliftClassifierPipeline.load>`.

## Things to know

- **Only load files you trust.** Like any pickle-based format, loading a joblib file can run
  code stored in it.
- **Keep the environment the same.** Load with the same versions of `multilift`, LightGBM and
  scikit-learn that saved the file, as their saved objects are not guaranteed to load across
  versions. Record them alongside the model, for instance in its `version` label.
- **The input columns must match.** The loaded pipeline expects the same feature columns it was
  trained on (see {doc}`pipelines`).

```python
import shutil

shutil.rmtree(folder)
```
