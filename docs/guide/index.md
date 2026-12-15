# Overview

The guide explains how `multilift` works and how to use each part of it. Each page runs on
simulated data from {func}`~multilift.datasets.make_uplift_data`, so you can copy any snippet
and run it as is.

- {doc}`concepts`: what uplift is, how several treatments are handled, and how the S- and
  T-learners estimate it.
- {doc}`pipelines`: the data a pipeline expects, preprocessing, fitting and prediction.
- {doc}`learners`: choosing the learner and setting LightGBM parameters, including separate
  parameters per arm.
- {doc}`policies`: turning predictions into decisions, with thresholds and subsets of
  treatments.
- {doc}`evaluation`: Qini curves, uplift by bin, business value and significance, for a
  randomized test and for a test of a deployed policy.
- {doc}`interpretation`: SHAP values for the predicted uplift.
- {doc}`tuning`: randomized search over hyperparameters, scored on uplift.
- {doc}`persistence`: saving a fitted pipeline and loading it elsewhere.

For a longer worked example, see {doc}`../examples/synthetic_walkthrough`.
