.PHONY: clean lint tox test setup docs docs-clean examples changelog

clean:
	@rm -rf build dist .eggs *.egg-info
	@rm -rf .benchmarks .coverage coverage.xml htmlcov report.xml .tox
	@find . -type d -name '.mypy_cache' -exec rm -rf {} +
	@find . -type d -name '__pycache__' -exec rm -rf {} +
	@find . -type d -name '*pytest_cache*' -exec rm -rf {} +
	@find . -type f -name "*.py[co]" -exec rm -rf {} +
	@find . -type f -name "coverage*.xml" -exec rm -rf {} +
	@find . -type f -name ".coverage_db*" -exec rm -rf {} +
	@find . -type d -name "htmlcov_*" -exec rm -rf {} +

lint:
	poetry run isort .
	poetry run black .
	poetry run ruff check --fix .

tox:
	poetry run tox -e lint

test:
	poetry run pytest

setup:
	poetry lock
	poetry install --all-groups

docs:
	poetry run sphinx-build -M html docs docs/_build

docs-clean:
	rm -rf docs/_build

examples:
	poetry run jupyter nbconvert --to markdown --execute examples/synthetic_walkthrough.ipynb

# Preview the release notes for the pull requests merged since the last tag.
changelog:
	pipx run git-cliff==2.14.2 --unreleased --strip all
