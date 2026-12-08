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

For continuous outcomes, use ``UpliftRegressorPipeline``:

.. code-block:: python

   from multilift.uplift import UpliftRegressorPipeline

   # Initialize and fit the pipeline
   pipeline = UpliftRegressorPipeline(
       "control",
       "treatment_A",
       "treatment_B",
       model_type="S",
       n_estimators=100,
   )
   pipeline.fit(X_train, t_train, y_train)

   # Get policy recommendations
   policy_df = pipeline.policy(X_test)

   # Evaluate model
   qini_auc, qini_df = pipeline.evaluate(X_test, t_test, y_test)

For binary outcomes (classification), use ``UpliftClassifierPipeline``:

.. code-block:: python

   from multilift.uplift import UpliftClassifierPipeline

   # Initialize and fit the classifier pipeline
   pipeline = UpliftClassifierPipeline(
       "control",
       "treatment_A",
       "treatment_B",
       model_type="S",
       n_estimators=100,
   )
   pipeline.fit(X_train, t_train, y_train)  # y_train should be binary (0/1)

   # Get policy recommendations
   policy_df = pipeline.policy(X_test)

   # Evaluate model
   qini_auc, qini_df = pipeline.evaluate(X_test, t_test, y_test)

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
