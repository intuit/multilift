# Roadmap

Planned work for `multilift`, grouped by area. Each item is tracked as a GitHub issue
labelled with its priority. See [CONTRIBUTING.md](./CONTRIBUTING.md) to pick one up.

- **P1**: next up.
- **P2**: after P1.
- **P3**: documentation and community.

## Learners (P1)

- X-Learner with multi-treatment support (needs a propensity per arm).
- R-Learner and DR-Learner, with cross-fitting.
- Any scikit-learn regressor or classifier as the base learner, not only LightGBM.
- Propensity support in `fit`: known per arm for randomized experiments, or fitted for
  observational data.
- Later: an uplift tree or causal forest learner.

## Policy (P1)

- Per-treatment costs in pipeline policies, choosing the treatment with the highest net
  uplift.
- Budget and capacity constraints: a maximum share or count per treatment, and a total
  budget.
- Off-policy value estimators (IPW and doubly robust) for logged data.
- Uncertainty intervals for predicted uplift, and a policy that treats only when the lower
  bound is above zero.

## Evaluation (P2)

- Multi-treatment Qini and AUUC weighted for unequal arm allocation.
- Per-arm and best-arm curves, uplift at *k*, and rank correlation with the true uplift on
  synthetic data.
- Uplift calibration: binned predicted uplift against observed uplift.
- Split `multilift/uplift/eval/_explore.py` into smaller modules.

## API (P2)

- scikit-learn compatible estimators (`get_params`, `set_params`, `clone`).
- `sample_weight` in `fit`.
- Polars and NumPy inputs.
- `multilift.metrics` and `multilift.policy` namespaces.

## Data and benchmarks (P2)

- An observational mode for `make_uplift_data`, with confounded assignment and adjustable
  overlap.
- Loaders for public datasets: Hillstrom, Criteo uplift, Lenta.
- Benchmarks against other uplift libraries, such as causalml and econml.

## Documentation and community (P3)

- Guides on choosing a learner and on randomized versus observational data.
- Notebooks: a budget-constrained campaign, and an end-to-end Hillstrom analysis.
- Issue and pull request templates, `good first issue` labels, and `CITATION.cff`.
