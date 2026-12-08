# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `multilift.datasets.make_uplift_data`: a simulated marketing experiment with up to three
  offers, each effective only for its own customer segment, binary or revenue outcomes,
  optional confounded assignment, and the ground truth (`mu`, `tau`, `propensity`) returned
  in an `UpliftDataset` with `subset`, `optimal_treatment` and `policy_value` helpers. On
  revenue, each offer costs the seller money on every order it applies to, and
  `contact_cost` (default $1.50) is charged per contacted customer, so the best policy leaves
  many customers untreated.
- `UpliftExploreEvaluator.metric_ate_optimal_policy` accepts `threshold`: customers whose
  best predicted uplift is not above it are left untreated and count as zero, matching the
  pipelines' `policy`. Without it, every customer is still assigned their top offer; the
  docstring now says so instead of describing the threshold rule.
- `examples/synthetic_walkthrough.ipynb`, with a rendered Markdown copy: evaluating a
  multi-treatment model on simulated data and checking each metric against the true uplift.
  Run it with the optional `examples` dependency group.

### Fixed

- `SLearnerTuner` is now importable from `multilift.uplift`, matching `TLearnerTuner`.
- `UpliftExploreEvaluator.plot_cumulative_gain_curve`: with several treatments, the summary
  box now compares the plotted policy's max gain with giving everyone each treatment
  ("Gain over giving everyone ..."). It previously showed, under a "vs Treat-All" label, how
  much targeting each treatment alone beat giving that treatment to everyone. Negative
  differences now show a minus sign instead of "+$-".
- `UpliftExploreEvaluator`: `metric_ate_optimal_policy`, `compute_uplift`,
  `compute_binned_uplift` (and so `plot_binned_uplift` and `plot_treatment`) and
  `describe_average_customer` matched each customer's recommended treatment to `t`, `y` and
  `X` by index label rather than by position. Inputs without a 0..n-1 index, such as a
  held-out set from `train_test_split`, silently gave wrong results.

### Tests

- `UpliftExploreEvaluator` estimates are checked against known uplift from
  `make_uplift_data`: on randomized data the 95% intervals for the policy value, per-bin
  uplift and treat-all uplift cover the truth, and on confounded data they do not.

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
