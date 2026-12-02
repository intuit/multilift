# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- `SLearnerTuner` is now importable from `multilift.uplift`, matching `TLearnerTuner`.

## [0.1.0] - Unreleased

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

[Unreleased]: https://github.com/intuit/multilift/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/intuit/multilift/releases/tag/v0.1.0
