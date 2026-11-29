.PHONY: setup pipeline test lint format check

setup:            ## Install dependencies and the package in editable mode
	pip install -r requirements.txt
	pip install -e .

pipeline:         ## Build processed data (needs data/raw and OLIST_PIPELINE_SALT)
	python -m olist_pipeline

test:             ## Run unit + end-to-end tests (synthetic data)
	pytest

lint:             ## Static checks
	ruff check .

format:           ## Auto-format
	ruff format .

check: lint test  ## What CI runs
	ruff format --check .
