# Inspired by: https://blog.mathieu-leplatre.info/tips-for-your-makefile-with-python.html
# 			   https://www.thapaliya.com/en/writings/well-documented-makefiles/

.DEFAULT_GOAL := help

PRE_COMMIT_HOOKS_IN_PIPELINE = \
	check-added-large-files check-ast check-json check-merge-conflict check-toml check-xml check-yaml \
	detect-private-key end-of-file-fixer trailing-whitespace ruff ruff-format yesqa poetry-check update-readme-title

help:  ## Display this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n\nTargets:\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-25s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

.PHONY: install
install:  ## Install the package for development along with pre-commit hooks.
	poetry install --with dev --with test
	poetry run pre-commit install

.PHONY: test
test:  ## Run the tests with pytest and generate coverage reports.
	poetry run pytest -vvs tests --typeguard-packages=src --junitxml=test-results.xml --cov --cov-report=xml \
		--cov-report=html --cov-report=term

.PHONY: pre-commit
pre-commit:  ## Run the pre-commit hooks.
	poetry run pre-commit run --all-files --verbose

.PHONY: pre-commit-pipeline
pre-commit-pipeline:  ## Run the pre-commit hooks for the pipeline.
	for hook in ${PRE_COMMIT_HOOKS_IN_PIPELINE}; do \
		poetry run pre-commit run $$hook --all-files --verbose; \
	done

.PHONY: regression
regression:  ## Check metrics against the committed regression baselines.
	poetry run python regression/runner.py

.PHONY: update-baselines
update-baselines:  ## Regenerate metric baselines after a sanctioned change (explain why in the commit).
	# bewer.__version__ (recorded in baselines) is 0.0.0 under a plain `poetry install`
	# because poetry uses its placeholder version instead of hatch-vcs. Reinstall via the
	# PEP 517 backend first so the baseline records the real PEP 440 version.
	poetry run pip install -e . --no-deps --force-reinstall
	poetry run python regression/runner.py --update

.PHONY: clean
clean:  ## Clean up the project directory removing __pycache__, .coverage, test results, etc.
	find . -type d -name "__pycache__" | xargs rm -rf {};
	rm -rf coverage.xml test-output.xml test-results.xml htmlcov .pytest_cache .ruff_cache

.PHONY: docs
docs:  ## Generate the project documentation.
	npx @redocly/cli build-docs docs/api/openapi.yaml -o docs/api/api-docs.html

.PHONY: run_docs
run_docs:  docs ## Run the documentation build and mock server.
	open docs/api/api-docs.html
	npx @stoplight/prism-cli mock -p 4013 docs/api/openapi.yaml
