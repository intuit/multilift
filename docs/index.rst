multilift Documentation
=======================

A Python library for multi-treatment uplift modeling: S-Learner and T-Learner
meta-learners for both continuous and binary outcomes, Qini-based evaluation, and
hyperparameter tuning.

Features
--------

- **Uplift Modeling**: Complete pipelines for uplift modeling with S-Learner and T-Learner approaches
- **Regression & Classification**: Support for both continuous and binary outcomes
- **Model Evaluation**: Qini curves, uplift bins, and SHAP values for model interpretability
- **Hyperparameter Tuning**: Built-in tuners for optimizing uplift models

Quick Start
-----------

For continuous outcomes, use ``UpliftRegressorPipeline``. The examples run on
``make_uplift_data``, a simulated test of three offers with known true uplift:

.. code-block:: python

   from multilift.datasets import make_uplift_data
   from multilift.uplift import UpliftRegressorPipeline

   # Continuous outcome: the seller's net revenue per customer
   data = make_uplift_data(40_000, outcome="continuous", random_state=0)
   train, test = data.subset(range(20_000)), data.subset(range(20_000, 40_000))

   # Initialize and fit the pipeline
   pipeline = UpliftRegressorPipeline(
       "control",
       "discount",
       "free_shipping",
       "loyalty_points",
       model_type="S",
       n_estimators=100,
   )
   pipeline.fit(train.X, train.t, train.y)

   # Get policy recommendations
   policy_df = pipeline.policy(test.X)

   # Evaluate model
   qini_auc, qini_df = pipeline.evaluate(test.X, test.t, test.y)

For binary outcomes (classification), use ``UpliftClassifierPipeline``:

.. code-block:: python

   from multilift.datasets import make_uplift_data
   from multilift.uplift import UpliftClassifierPipeline

   # Binary outcome (the default): conversion, 0/1
   data = make_uplift_data(40_000, random_state=0)
   train, test = data.subset(range(20_000)), data.subset(range(20_000, 40_000))

   # Initialize and fit the classifier pipeline
   pipeline = UpliftClassifierPipeline(
       "control",
       "discount",
       "free_shipping",
       "loyalty_points",
       model_type="S",
       n_estimators=100,
   )
   pipeline.fit(train.X, train.t, train.y)

   # Get policy recommendations
   policy_df = pipeline.policy(test.X)

   # Evaluate model
   qini_auc, qini_df = pipeline.evaluate(test.X, test.t, test.y)

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/uplift
   api/datasets

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
