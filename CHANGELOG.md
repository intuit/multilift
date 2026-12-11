# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/). From 0.1.2 on, each release section is generated
from the titles of the merged pull requests when the release is published.

## [Unreleased]

## [0.1.1] - 2026-12-10

### Added

- `multilift.datasets` with `make_uplift_data` and `UpliftDataset`: synthetic multi-treatment
  data with known treatment effects, for learning the library and checking evaluation
  metrics against the truth.
- `threshold` argument on `UpliftExploreEvaluator.metric_ate_optimal_policy`, applying the
  same rule as `UpliftRegressorPipeline.policy`. Individuals left untreated count as zero
  effect.
- `examples/synthetic_walkthrough.ipynb` end-to-end notebook, an optional `examples`
  Poetry group, `make examples`, and a CI job that executes the notebook.

### Fixed

- Cumulative gain plot summary for multi-treatment models now reports the plotted policy's
  gain over giving everyone each treatment ("Gain over giving everyone ...").
- Recommended treatments are no longer aligned by pandas index in the explore evaluator's
  binned uplift, ATE and covariate-profile calculations.
- `metric_ate_optimal_policy` returns 0.0 instead of NaN when `threshold` leaves everyone
  untreated.
- Rollout threshold is shown with two decimals in exploit evaluator plots.

## [0.1.0] - 2026-12-07

Initial open-source release.

### Added

- `UpliftRegressorPipeline` and `UpliftClassifierPipeline`: end-to-end multi-treatment
  uplift pipelines with preprocessing, prediction, policy assignment, evaluation, SHAP
  explanation, and save/load.
- S-Learner and T-Learner meta-learners in regressor and classifier form, with
  per-treatment independent learners for the T-Learner.
- `UpliftExploreEvaluator` for randomized data and `UpliftExploitEvaluator` for
  policy-assigned deployment data.
- Qini curve, Qini AUC, binned uplift, and inverse-propensity-weighting utilities.
- `SLearnerTuner` and `TLearnerTuner` with Qini and top-decile scoring.
- `OneHotPreprocessor` with fitted-state guard.

[Unreleased]: https://github.com/intuit/multilift/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/intuit/multilift/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/intuit/multilift/releases/tag/v0.1.0
