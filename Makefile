test:
	uv run pytest tests

test-templated-agents:
	uv run pytest tests/integration/test_templated_patterns.py

test-e2e:
	set -a && . tests/cicd/.env && set +a && uv run pytest tests/cicd/test_e2e_deployment.py -v

generate-lock:
	uv run --no-config python -m google.agents.cli.scaffold.utils.generate_locks

lint:
	uv sync --dev --extra lint
	uv run python tools/ci/check_conventions.py --fix
	uv run ruff check . --config pyproject.toml --fix
	uv run ruff format . --config pyproject.toml
	uv run ty check ./src/google/agents/cli ./tests
lint-check:
	uv sync --dev --extra lint
	uv run python tools/ci/check_conventions.py
	uv run ruff check . --config pyproject.toml
	uv run ruff format . --check --config pyproject.toml
	uv run ty check ./src/google/agents/cli ./tests
lint-templated-agents:
	uv run tests/integration/test_template_linting.py

link-check:
	git ls-files | grep "\.md$$" | xargs uv run python tools/ci/link_check.py

.PHONY: docs docs-build
docs:
	uv run mkdocs serve -f docs/mkdocs.yml

docs-build:
	uv run mkdocs build -f docs/mkdocs.yml

clean:
	rm -rf target/* site/

install:
	uv sync --dev --extra lint --frozen

SCENARIO ?= support_bot
PROJECT_ID ?= agents-cli-test-cicd-u75kiv
REGION ?= europe-west4

simulate:
	gcloud builds submit . \
		--config tools/simulator/cloudbuild/simulate.yaml \
		--substitutions _SCENARIO=$(SCENARIO) \
		--region $(REGION) \
		--project $(PROJECT_ID) \
		--gcs-source-staging-dir gs://$(PROJECT_ID)-logs-data/source \
		--async
	@echo "Artifacts will be at: https://console.cloud.google.com/storage/browser/$(PROJECT_ID)-logs-data/simulator/$(SCENARIO)/"

test-windows:
	uv run python tools/ci/run_windows_shadow_ci.py
