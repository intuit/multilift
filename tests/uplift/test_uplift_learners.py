import pytest
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from multilift.datasets import make_uplift_data
from multilift.uplift import UpliftClassifierPipeline, UpliftRegressorPipeline

CASES = [
    (UpliftRegressorPipeline, "continuous", Ridge()),
    (UpliftRegressorPipeline, "continuous", HistGradientBoostingRegressor(max_iter=10)),
    (UpliftRegressorPipeline, "continuous", RandomForestRegressor(n_estimators=5)),
    (UpliftClassifierPipeline, "binary", LogisticRegression(max_iter=1000)),
    (UpliftClassifierPipeline, "binary", HistGradientBoostingClassifier(max_iter=10)),
    (UpliftClassifierPipeline, "binary", RandomForestClassifier(n_estimators=5)),
]


@pytest.fixture(scope="module")
def datasets():
    return {
        outcome: make_uplift_data(1_500, outcome=outcome, random_state=0)
        for outcome in ("continuous", "binary")
    }


def _fitted_models(pipeline):
    model = pipeline.model
    if pipeline.model.__class__.__name__.startswith("T"):
        return [model.model_c, *model.models_t.values()]
    return list(model.models.values())


@pytest.mark.parametrize("model_type", ["S", "T"])
@pytest.mark.parametrize(("pipeline_cls", "outcome", "learner"), CASES)
def test_custom_learner_is_cloned_for_every_model(
    datasets, pipeline_cls, outcome, learner, model_type
):
    data = datasets[outcome]
    pipeline = pipeline_cls(
        "control", *data.treatment_names, model_type=model_type, learner=learner
    ).fit(data.X, data.t, data.y)

    models = _fitted_models(pipeline)
    assert all(type(m) is type(learner) for m in models)
    assert len({id(m) for m in [learner, *models]}) == len(models) + 1
    with pytest.raises(Exception, match="not fitted"):
        check_is_fitted(learner)
    assert pipeline.predict(data.X).shape == (len(data.X), len(data.treatment_names))


@pytest.mark.parametrize("pipeline_cls", [UpliftRegressorPipeline, UpliftClassifierPipeline])
def test_control_and_per_treatment_learners(datasets, pipeline_cls):
    regression = pipeline_cls is UpliftRegressorPipeline
    data = datasets["continuous" if regression else "binary"]
    control = Ridge() if regression else LogisticRegression(max_iter=1000)
    forest_cls = RandomForestRegressor if regression else RandomForestClassifier
    first = data.treatment_names[0]

    pipeline = pipeline_cls(
        "control",
        *data.treatment_names,
        model_type="T",
        control_learner=control,
        treatment_learners={first: forest_cls(n_estimators=5)},
    ).fit(data.X, data.t, data.y)

    assert type(pipeline.model.model_c) is type(control)
    assert type(pipeline.model.models_t[first]) is forest_cls
    others = [pipeline.model.models_t[name] for name in data.treatment_names[1:]]
    assert all(type(m).__name__.startswith("LGBM") for m in others)


def test_save_and_load_keeps_learners(datasets, tmp_path):
    data = datasets["continuous"]
    pipeline = UpliftRegressorPipeline("control", *data.treatment_names, learner=Ridge())
    pipeline.fit(data.X, data.t, data.y)

    loaded = UpliftRegressorPipeline.load(pipeline.save(tmp_path / "model", version="1"))
    loaded.fit(data.X, data.t, data.y)

    assert all(isinstance(m, Ridge) for m in loaded.model.models.values())


@pytest.mark.parametrize(
    ("pipeline_cls", "kwargs", "error", "match"),
    [
        (UpliftRegressorPipeline, {"learner": Ridge(), "n_estimators": 5}, ValueError, "LightGBM"),
        (UpliftRegressorPipeline, {"control_learner": Ridge()}, ValueError, "model_type='T'"),
        (
            UpliftRegressorPipeline,
            {"model_type": "T", "treatment_learners": {"nope": Ridge()}},
            ValueError,
            "unknown treatments",
        ),
        (UpliftRegressorPipeline, {"learner": LogisticRegression()}, TypeError, "regressor"),
        (UpliftClassifierPipeline, {"learner": Ridge()}, TypeError, "predict_proba"),
        (UpliftClassifierPipeline, {"learner": SVC()}, TypeError, "predict_proba"),
    ],
)
def test_invalid_learners(pipeline_cls, kwargs, error, match):
    with pytest.raises(error, match=match):
        pipeline_cls("control", "discount", **kwargs)


@pytest.mark.parametrize("model_type", ["S", "T"])
@pytest.mark.parametrize(("pipeline_cls", "outcome", "learner"), CASES)
def test_shap_with_custom_learner(datasets, pipeline_cls, outcome, learner, model_type):
    data = datasets[outcome]
    pipeline = pipeline_cls(
        "control", *data.treatment_names, model_type=model_type, learner=learner
    ).fit(data.X, data.t, data.y)
    x_encoded = pipeline.preprocess(data.X.head(20))

    if isinstance(learner, Ridge | LogisticRegression):
        with pytest.raises(TypeError, match="tree-based"):
            pipeline.model.get_shap_values(x_encoded)
        return

    shap_values = pipeline.model.get_shap_values(x_encoded)
    assert all(values.shape == x_encoded.shape for values in shap_values.values())
