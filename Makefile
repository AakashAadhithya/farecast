# FareCast shortcuts. Run `make help` for the list.
# Values from .env (FARECAST_API_KEY etc.) are exported to every command.
-include .env
export

PY ?= python
API ?= http://localhost:8000

.PHONY: help setup up down mlflow pipeline dag metrics worker test report lint format demo-drift logs clean-docker

help:  ## show this help
	@grep -E '^[a-z-]+:.*## ' Makefile | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup:  ## install Python packages, initialise git + DVC, configure the local DVC remote
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .
	test -d .git || git init
	test -d .dvc || dvc init
	mkdir -p $(HOME)/dvc-storage/farecast
	dvc remote add -d -f localstore $(HOME)/dvc-storage/farecast
	@test -f .env || (cp .env.example .env && echo "Created .env - change FARECAST_API_KEY")

up:  ## build and start all services (MLflow, model server, backend, frontend, monitoring)
	docker compose up -d --build

down:  ## stop all services (data volumes are kept)
	docker compose down

mlflow:  ## start only the MLflow server (enough to run the pipeline)
	docker compose up -d --build mlflow

pipeline:  ## run the DVC pipeline (only stages whose inputs changed)
	dvc repro

dag:  ## print the pipeline graph
	dvc dag

metrics:  ## show DVC metrics (data quality, model, drift)
	dvc metrics show

worker:  ## run the retraining worker (executes jobs from the console and drift alerts)
	$(PY) -m farecast.pipeline.worker --api $(API)

test:  ## run all tests and write the test report
	mkdir -p reports
	$(PY) -m pytest --junitxml=reports/junit.xml
	$(PY) scripts/make_test_report.py

report: ## regenerate docs/test_report.md from the last test run
	$(PY) scripts/make_test_report.py

lint:  ## check code style (ruff + black)
	ruff check src backend model_server frontend tests scripts
	black --check src backend model_server frontend tests scripts

format:  ## auto-format the code
	ruff check --fix src backend model_server frontend tests scripts
	black src backend model_server frontend tests scripts

demo-drift:  ## demo: treat January 2025 as new data (expect drift -> alert -> retrain)
	curl -s -X POST $(API)/api/v1/pipeline/jobs -H "X-API-Key: $(FARECAST_API_KEY)" \
	  -H "Content-Type: application/json" -d '{"job_type":"ingest_month","month":"2025-01"}'; echo

logs:  ## follow the service logs
	docker compose logs -f --tail=50

clean-docker:  ## remove containers AND volumes (deletes MLflow runs and Grafana state)
	docker compose down -v
