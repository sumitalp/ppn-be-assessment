# =========================================================
# arXiv Data Ingestion, Analytics & RAG Pipeline — Dev Commands
# =========================================================
COMPOSE      := docker compose
TEST_COMPOSE := docker compose -f docker-compose.test.yml

# Ingestion defaults (override on the command line, e.g. make ingest TOTAL=50)
QUERY       ?= cat:cs.AI OR cat:cs.LG OR cat:cs.CL
START       ?= 0
MAX_RESULTS ?= 50
TOTAL       ?= 100

.DEFAULT_GOAL := help
.PHONY: help build up down restart logs ps test test-local coverage audit ingest wipe eval migrate clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## Build all service images
	$(COMPOSE) build

up: ## Build & start all services (db, ollama, api, ingestion) detached
	$(COMPOSE) up --build -d

down: ## Stop all services and remove containers
	$(COMPOSE) down

restart: ## Restart all services
	$(COMPOSE) restart

logs: ## Follow logs of all services
	$(COMPOSE) logs -f

ps: ## Show service status
	$(COMPOSE) ps

test: ## Run the full (mocked) test suite inside Docker
	-$(TEST_COMPOSE) down --remove-orphans >/dev/null 2>&1
	$(TEST_COMPOSE) up --build --abort-on-container-exit --exit-code-from test; status=$$?; \
	$(TEST_COMPOSE) down --remove-orphans; \
	exit $$status

test-local: ## Run the test suite on the host (requires venv with dev deps)
	python -m pytest -v

coverage: ## Run tests with coverage report inside Docker
	$(TEST_COMPOSE) build test
	$(TEST_COMPOSE) run --rm --no-deps test pytest --cov=app --cov-report=term-missing
	$(TEST_COMPOSE) down --remove-orphans

audit: ## Security-scan production dependencies with pip-audit inside Docker
	$(TEST_COMPOSE) build test
	$(TEST_COMPOSE) run --rm --no-deps -e XDG_CACHE_HOME=/tmp test pip-audit -r requirements.txt

ingest: ## Run a manual ingestion batch inside Docker
	$(COMPOSE) run --rm ingestion python -m app.cli fetch --query "$(QUERY)" --start $(START) --max-results $(MAX_RESULTS) --total $(TOTAL)

wipe: ## Wipe all ingested data (interactive confirmation)
	$(COMPOSE) run --rm -it ingestion python -m app.cli wipe

eval: ## Evaluate retrieval quality on the golden set (needs a running, ingested stack)
	$(COMPOSE) run --rm ingestion python -m app.cli evaluate-retrieval --golden-set tests/eval/golden_set.json

migrate: ## Apply pending Alembic migrations inside Docker
	$(COMPOSE) run --rm --no-deps ingestion alembic upgrade head

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache tests/.pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -not -path './.git/*' -exec rm -rf {} +
