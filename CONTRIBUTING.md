# Contributing to multilift

Contributions are welcome — bug reports, documentation fixes, and new features alike.

This project follows the [Contributor Covenant](./CODE_OF_CONDUCT.md). By
participating, you agree to abide by its terms.

## Reporting bugs

Open a GitHub issue with:

- what you expected and what happened instead
- a minimal reproducible example
- versions (`python --version`, `pip show multilift`, and the relevant
  numpy / pandas / scikit-learn / lightgbm versions)
- the full traceback

## Development setup

This project uses [Poetry](https://python-poetry.org/).

```shell
git clone https://github.com/intuit/multilift.git
cd multilift
make setup                      # poetry lock && poetry install --all-groups
poetry run pre-commit install   # optional, runs the linters on commit
```

Verify your environment:

```shell
make test
```

## Making a change

1. Fork the repository and create a branch from `main`
   (`feat/...`, `fix/...`, or `docs/...`).
2. Write a failing test first where practical — the suite is the specification.
3. Implement the change.
4. Run `make lint` and `make test` until both pass.
5. Open a pull request describing the motivation and the approach. Give it a
   [Conventional Commits](https://www.conventionalcommits.org/) title such as
   `feat: add X` or `fix: handle Y`: pull requests are squash-merged, and the title
   becomes the `CHANGELOG.md` entry. `feat` is listed under Added, `fix` under Fixed,
   `perf`/`refactor` under Changed, and `docs`/`examples` under Documentation; `chore`,
   `ci`, `test`, `style` and `build` are left out. Do not edit `CHANGELOG.md` yourself.

## Code standards

- **Style** — PEP 8 with a 100-character line limit, enforced by `isort`, `black`,
  and `ruff`. Run `make lint`; do not add per-file formatting exceptions.
- **Type hints** — required on all public functions and methods.
- **Docstrings** — numpy style (`ruff` is configured with `convention = "numpy"`).
  Document parameters, returns, and raised exceptions.
- **Comments** — keep them minimal. Explain *why*, not *what*; the code should make the
  *what* obvious.
- **Python** — target 3.11+. Use `X | Y` unions rather than `Union[X, Y]`.
- **Imports** — prefer module-level imports.

## Testing

- Framework is `pytest`, with `pytest-cov` and `pytest-xdist` available.
- Mirror the source layout: tests for `multilift/uplift/classifier.py` live in
  `tests/uplift/test_uplift_classifier.py`.
- Generate test data in-process. Do not commit datasets, `.csv`/`.parquet` files, or
  pickled models — `.gitignore` blocks them deliberately.
- Fitting models is slow, so data-generation and fitted-model fixtures use
  `scope="module"`. A test that **mutates** a fixture must build its own local instance
  instead, or it will corrupt state for every later test in the module.
- Use a broad coverage target (`--cov=multilift.uplift`). Narrow targets such as
  `--cov=multilift.uplift.classifier` raise a `TypeError` from coverage's tracing of
  numpy/pandas.

## Architecture notes

- **Pipelines wrap meta-learners.** `UpliftRegressorPipeline` and
  `UpliftClassifierPipeline` add preprocessing, policy assignment, evaluation, SHAP, and
  save/load on top of the learners in `multilift/uplift/meta/`.
- **The regressor leads; the classifier follows.** When adding a feature, implement it in
  `regressor.py` first, then bring `classifier.py` to parity so the two interfaces stay
  symmetrical.
- **Shared logic lives in `_utils.py`.** Helpers used by both pipelines (for example
  `_apply_threshold`) belong in `multilift/uplift/_utils.py`, not duplicated.

## Documentation

The documentation is a Sphinx site in `docs/`, published to GitHub Pages from `main`:

- `docs/guide/` holds the user guide, written in
  [MyST Markdown](https://myst-parser.readthedocs.io/). Update the relevant page when you
  change how something is used.
- `docs/api/` holds the API reference. Public API changes need a matching entry there.
- `docs/examples/` links to the notebooks in `examples/`, rendered from their saved outputs.

Every ```` ```python ```` block in `README.md` and in the Markdown pages of `docs/` runs as a test
(`tests/test_docs_examples.py`), so `make test` fails when an example breaks or calls something
deprecated. The blocks on a page run in order and share one namespace; keep their data small so
they stay fast. Use another language tag, such as `text`, for code that should not run.

Build the docs locally with `make docs`; CI builds them with warnings treated as errors.

## Releasing (maintainers)

Releases are published to PyPI by `.github/workflows/release.yml` using
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/); no API tokens are stored.

1. On a branch, bump `version` in `pyproject.toml` and merge to `main`. Run
   `make changelog` to preview the notes for the pull requests merged since the last
   release.
2. Tag the merge commit and push the tag:

   ```shell
   git tag -s vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```

3. The workflow runs CI, checks that the tag matches the package version and is on
   `main`, then publishes to TestPyPI. Approve the `pypi` deployment in the Actions run to
   publish to PyPI. It then creates a GitHub Release with notes generated by
   [git-cliff](https://git-cliff.org/) (configured in `cliff.toml`) and commits the same
   notes to `CHANGELOG.md` on `main` as `docs: update changelog for vX.Y.Z`.

To rehearse without releasing, run the workflow manually from the Actions tab: it builds
the selected ref and publishes to TestPyPI only.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](./LICENSE).
