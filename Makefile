# Data Science Foundations for Data Engineers - common tasks
# Usage: make setup && make data && make run && make test

PYTHON ?= python3
VENV ?= .venv
export PYTHONPATH := src
# Small data: single-threaded BLAS/OpenMP is fastest and avoids oversubscription.
export OMP_NUM_THREADS ?= 1

.PHONY: help setup data run sql notebooks notebooks-exec test lint format clean all up down docker-run

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-16s %s\n",$$1,$$2}'

setup:  ## create a virtualenv and install dependencies
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements-dev.txt
	$(VENV)/bin/pip install -e .
	@echo "Activate with: source $(VENV)/bin/activate"

data:  ## generate the synthetic dataset into data/raw/
	$(PYTHON) scripts/generate_data.py

run:  ## run the full analysis -> reports/ab_test_decision_memo.md + figures
	$(PYTHON) scripts/run_analysis.py

sql:  ## run every DuckDB query in sql/ and print results
	$(PYTHON) scripts/run_sql.py all

notebooks:  ## (re)build notebooks from source without executing
	$(PYTHON) scripts/build_notebooks.py

notebooks-exec:  ## (re)build and execute notebooks (needs ipykernel)
	$(PYTHON) scripts/build_notebooks.py --execute

test:  ## run the test suite
	$(PYTHON) -m pytest -q

lint:  ## static checks
	ruff check .

format:  ## auto-format code
	ruff format src tests scripts

clean:  ## remove generated data, caches and figures
	rm -rf data/raw data/*.duckdb reports/figures/*.png reports/*.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache

all: data run test  ## generate, analyse, test

up:  ## start JupyterLab in Docker (http://localhost:8888)
	docker compose up --build lab

down:  ## stop containers
	docker compose down

docker-run:  ## run the whole pipeline in Docker
	docker compose run --rm --build pipeline
