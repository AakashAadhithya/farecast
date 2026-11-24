# Reading order: learning the codebase

Follow the data from raw file to rider. Each step lists the files, the DA3408 topic it
exercises, and questions to be able to answer afterwards (likely viva questions). The full
component-to-course map is in [course_alignment.md](course_alignment.md).

## 1. The control surface and environment (30 min)
- `params.yaml`, `dvc.yaml`, `Makefile`, `environment.yml`
- Course: Git + Conda (Module 1), DVC for CI (Lectures 2 and 11)
- Can you explain: why `prepare_incoming` is a separate stage? What `persist: true` does on
  `data/raw`? Which stages re-run if you change `train.lightgbm.num_leaves`? (`dvc status` to
  check) How `environment.yml` and `requirements.txt` relate?

## 2. Shared plumbing (30 min)
- `src/farecast/config.py`, `exceptions.py`, `logging_utils.py`, `tracking.py`, `spark_utils.py`
- Can you explain: what `track_stage` records and who reads it? Why is Arrow disabled in Spark?
  Why Spark's scratch space goes to `data/spark_tmp`? Which paths the git dirty check ignores?

## 3. Data engineering and data quality (2 h)
- `src/farecast/data/download.py`, `data/validate.py`, `data/expectations.py`
- `scripts/inspect_rejections.py`
- `src/farecast/features/build_features.py`, `features/prepare_incoming.py`
- Course: Spark ETL, lazy evaluation, shuffles, broadcast joins (Lecture 7); cleaning
  (Assignment A3); Great Expectations (Module 2, Lecture 3)
- Can you explain: why Flex Fare trips are out of scope rather than rejected, and what the data
  showed? Which calls are actions vs transformations in `validate_month`? What
  `dropDuplicates()` costs (a shuffle)? The difference between the hard and soft expectation
  suites? Why pair statistics use only the training split (leakage)?

## 4. Features and models (1.5 h)
- `src/farecast/features/transform.py` (the most important file)
- `src/farecast/models/predictors.py`, `models/metrics.py`, `models/pyfunc_model.py`
- Can you explain: training/serving skew and how one transform prevents it (and why no feature
  store is needed)? Why L1 objective? How the price range is computed? Why SHAP values sum to the
  prediction? What `model_run_id` in the output is for?

## 5. Experiment tracking and the registry (1 h)
- `src/farecast/models/train.py`, `models/evaluate.py`, `MLproject`, `python_env.yaml`
- Course: MLflow tracking and autolog, projects, registry, aliases (Lecture 3, MLflow
  exercises 1-5)
- Can you explain: what autolog records and what is logged besides it? Nested runs? How a run
  maps to a git commit? The champion/challenger promotion rule and what happens to each alias?
  Why `mlflow run` needs `MLFLOW_TRACKING_URI` and `PYTHONPATH=src`?

## 6. Drift and retraining (1 h)
- `src/farecast/monitoring/drift.py`, `scripts/drift_preview.py`, `pipeline/worker.py`
- Course: DVC experiments (Lecture 11)
- Can you explain: the PSI formula? Why the KS statistic, not the p-value? How the thresholds
  were calibrated from normal weeks? The full loop from drift to a new model serving? What
  `dvc exp run -S` does to params.yaml, and why the worker commits afterwards?

## 7. Serving and the backend (1.5 h)
- `model_server/serve.py` (Lecture 10: MLflow serving; Module 4: smoke test and rollback)
- `backend/farecast_api/main.py`, `settings.py`, `schemas.py`, `errors.py`, `security.py`
- `backend/farecast_api/services/*.py`, `routers/*.py`
- Can you explain: why a supervisor around `mlflow models serve`? What the smoke test checks and
  why `/ping` is not enough? How the backend finds the version from the run ID? How loose
  coupling is achieved? How the job queue avoids duplicate retrains? Why importing the app
  creates no files?

## 8. Monitoring (1 h)
- `backend/farecast_api/metrics.py`, `monitoring/prometheus/*.yml`,
  `monitoring/alertmanager/alertmanager.tmpl.yml`, `monitoring/grafana/dashboards/*.json`
- Course: Prometheus, recording rules, alerting, Grafana (Lecture 9, `Monitoring/ai_app.py`,
  Assignment A4)
- Can you explain: counter vs gauge vs histogram vs summary (`_sum`/`_count`)? Why metrics have
  their own port? Where the `client` label comes from? What `rate()` and `histogram_quantile()`
  compute? The path from `farecast_drift_detected` to a retrain job? How the dashboard meets each
  of the 7 commandments?

## 9. Packaging (45 min)
- `*/Dockerfile`, `docker-compose.yml`
- Course: Docker, multi-stage builds, Compose (Lectures 4-5, Module 3)
- Can you explain: what each stage of a multi-stage build contains? Why each service is its own
  image? How the frontend image gets the user manual (`additional_contexts`)? Why
  `--allowed-hosts` on MLflow? Which data survives `docker compose down` (volumes)?

## 10. Frontend and tests (1 h)
- `frontend/app.py`, `frontend/views/*.py`, `frontend/farecast_ui/*.py`, `frontend/.streamlit/config.toml`
- `tests/conftest.py`, `tests/**` (including `tests/frontend` with Streamlit's `AppTest`),
  `scripts/make_test_report.py`, `docs/test_plan.md`
- Can you explain: how the app reaches the system (only `BACKEND_URL`)? What `@st.fragment(run_every=10)`
  refreshes? Where the operator key is kept? How `AppTest` runs a page with a fake API client?
