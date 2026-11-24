# Reading order: learning the codebase

Follow the data from raw file to rider. Each step lists the files, the course topic it
exercises, and questions to be able to answer afterwards (likely viva questions).

## 1. The control surface (30 min)
- `params.yaml`, `dvc.yaml`, `Makefile`
- Course: DVC for CI (Lecture 2, 11)
- Can you explain: why `prepare_incoming` is a separate stage? What `persist: true` does on
  `data/raw`? Which stages re-run if you change `train.lightgbm.num_leaves`? (`dvc status` to check)

## 2. Shared plumbing (30 min)
- `src/farecast/config.py`, `exceptions.py`, `logging_utils.py`, `tracking.py`, `spark_utils.py`
- Can you explain: what `track_stage` records and who reads it? Why is Arrow disabled in Spark?

## 3. Data engineering with Spark (1.5 h)
- `src/farecast/data/download.py`, `data/validate.py`
- `src/farecast/features/build_features.py`, `features/prepare_incoming.py`
- Course: Spark ETL, lazy evaluation, shuffles, broadcast joins (Lecture 7)
- Can you explain: which calls are actions vs transformations in `validate_month`? Why the
  zone join uses `F.broadcast`? Why pair statistics use only the training split (leakage)?
  Why samples are sorted before writing (DVC caching)?

## 4. Features and models (1.5 h)
- `src/farecast/features/transform.py` (the most important file)
- `src/farecast/models/predictors.py`, `models/metrics.py`, `models/pyfunc_model.py`
- Can you explain: training/serving skew and how one transform prevents it? Why L1 objective?
  How the price range is computed? Why SHAP values sum to the prediction?

## 5. Experiment tracking and the registry (1 h)
- `src/farecast/models/train.py`, `models/evaluate.py`, `MLproject`, `python_env.yaml`
- Course: MLflow tracking, projects, registry, aliases (Lecture 3, MLflow exercises 1-5)
- Can you explain: what is logged besides autolog? Nested runs? How a run maps to a git commit?
  The promotion rule? How rollback works with `@previous`?

## 6. Drift and retraining (45 min)
- `src/farecast/monitoring/drift.py`, `pipeline/params_editor.py`, `pipeline/worker.py`
- Can you explain: PSI formula and thresholds? Why the KS statistic, not the p-value? The full
  loop from drift to a new model serving? Why the worker commits params.yaml before `dvc repro`?

## 7. Serving and the backend (1.5 h)
- `model_server/serve.py` (Lecture 10: MLflow serving)
- `backend/farecast_api/main.py`, `settings.py`, `schemas.py`, `errors.py`, `security.py`
- `backend/farecast_api/services/*.py`, `routers/*.py`
- Can you explain: why a supervisor around `mlflow models serve`? How loose coupling is achieved?
  What each HTTP status means? How the job queue avoids duplicate retrains?

## 8. Monitoring (1 h)
- `backend/farecast_api/metrics.py` (custom collector), `monitoring/prometheus/*.yml`,
  `monitoring/alertmanager/alertmanager.tmpl.yml`, `monitoring/grafana/dashboards/*.json`
- Course: Prometheus, recording rules, alerting, Grafana (Lecture 9, Assignment 4)
- Can you explain: counter vs gauge vs histogram vs summary? What `rate()` and
  `histogram_quantile()` compute? The path from `farecast_drift_detected` to a retrain job?

## 9. Packaging (45 min)
- `*/Dockerfile`, `docker-compose.yml`, `frontend/nginx/default.conf.template`,
  `frontend/docker-entrypoint.d/40-farecast-config.sh`
- Course: Docker, Compose (Lectures 4-5, Module 3 assignment)
- Can you explain: why each service is its own image? How config.js is generated? Why
  `--allowed-hosts` on MLflow? Which data survives `docker compose down` (volumes)?

## 10. Frontend and tests (1 h)
- `frontend/site/*.html`, `assets/api.js`, `assets/estimator.js`, `assets/console.js`
- `tests/conftest.py`, `tests/**`, `scripts/make_test_report.py`, `docs/test_plan.md`
