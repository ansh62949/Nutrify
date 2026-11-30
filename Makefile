# Nutrify Automation Makefile
# Cross-platform developer convenience targets for local testing and validation

PYTHON ?= python

.PHONY: help install test lint audit run-api run-web ci clean

help:
	@echo "Available targets:"
	@echo "  make install   - Install Python and Node.js dependencies"
	@echo "  make test      - Run full unittest test suites (core and backend)"
	@echo "  make lint      - Lint Python codebase using ruff"
	@echo "  make audit     - Run nutrition, config, dataset, and notebook integrity audits"
	@echo "  make run-api   - Start FastAPI backend in CPU mock mode"
	@echo "  make run-web   - Start React/Vite development frontend"
	@echo "  make ci        - Run complete CI validation pipeline locally"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	cd frontend && npm install

test:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m unittest discover -s tests/backend -v

lint:
	ruff check --select E,F,W --ignore E501,E402 backend nutrify ml/adapters tools tests

audit:
	$(PYTHON) tools/audit_nutrition_data.py
	$(PYTHON) tools/validate_configs.py
	$(PYTHON) tools/validate_indian_dataset.py
	$(PYTHON) tools/validate_notebooks.py

run-api:
	uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

run-web:
	cd frontend && npm run dev

ci: lint audit test
