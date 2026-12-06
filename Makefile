.PHONY: setup data train run test lint docker-up

PYTHON := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy
UVICORN := .venv/bin/uvicorn

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e "./backend[dev,data]"
	cd frontend && npm install

data:
	cd backend && ../$(PYTHON) scripts/download_data.py
	cd backend && ../$(PYTHON) scripts/prepare_data.py

train:
	cd backend && ../$(PYTHON) scripts/train.py

run:
	cd backend && ../$(UVICORN) healthtrack.main:app --reload --port 8000

test:
	cd backend && ../$(PYTEST)
	cd frontend && npm test -- --run

lint:
	cd backend && ../$(RUFF) check .
	cd backend && ../$(RUFF) format --check .
	cd backend && ../$(MYPY) healthtrack scripts
	cd frontend && npm run lint && npm run typecheck

docker-up:
	docker compose up --build
