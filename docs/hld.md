# FareCast high-level design

## 1. Problem and success measures

Riders and dispatchers want to know, before a trip starts, roughly what a New York City yellow
taxi ride will cost and how long it will take. FareCast answers from four inputs known in advance:
pickup zone, drop-off zone, pickup date and time, passenger count. Because fares and traffic
change over time (new surcharges, seasons, events), the model must be monitored and refreshed.

| Goal | Measure | Target (params.yaml `evaluate`) |
|---|---|---|
| Useful fare estimate | MAE on the held-out test week | at most $6.00 (tighten after the first run) |
| Useful time estimate | MAE on the held-out test week | at most 8 minutes |
| Honest ranges | share of actual fares inside the shown range | at least 70% |
| Fast answers | 95th percentile latency of `/api/v1/predict` | under 500 ms |
| Self-maintenance | drift on new data triggers retraining; new model replaces old only if better | demonstrated on January 2025 |
| Reproducibility | every model traceable to a git commit and an MLflow run ID | 100% |

## 2. Overall approach

The system is split into an **offline pipeline** (batch, runs on the host where the data and
git repository live) and **online services** (Docker Compose). They meet in two places only:
the MLflow model registry (models) and the `reports/` folder (pipeline results). This keeps the
heavy data stack (Java, Spark, 500 MB of data) out of the serving containers and lets each
side evolve on its own.

## 3. Design choices and rationale

### Data

- **Real data, monthly.** NYC TLC publishes one Parquet file per month (3-4 million yellow
  trips each). Monthly arrival makes "new data" real rather than simulated, and January 2025
  contains a genuine pricing change (the Manhattan congestion relief zone fee), which gives the
  drift monitor something real to detect.
- **Spark for ingestion and features** (instead of pandas): 6 months is about 20 million rows,
  more than comfortably fits in pandas on an 11 GB VM. Spark processes it in partitions, and the
  same code scales to more months or a cluster by changing `spark.master`. Ray was the
  alternative; Spark was chosen because the work is SQL-like (filters, joins, group-bys) where
  Spark's optimiser shines.
- **Fixed schema with explicit casts.** TLC changed column types between years
  (passenger_count, VendorID) and added a column in 2025. Each file is read separately and cast
  to one schema, so the pipeline never depends on Spark's schema merging.
- **Named quality rules and a gate.** Each rejected row is labelled with the first rule it
  breaks, so the data quality report explains *why* data was dropped. A month rejecting more
  than 30% stops the pipeline before training.
- **Broadcast joins** for the 265-row zone table: the large trips table is never shuffled.

### Features and leakage

- Only information known before the trip is a model input. Trip distance and duration are
  known only afterwards, so they enter as **historical medians per zone pair**, computed on the
  training split only (never on validation or test rows).
- **One transform for training and serving** (`features/transform.py`). The pyfunc model calls
  the same function on live requests, which removes training/serving skew by construction.
- Rare or unseen zone pairs fall back to borough-pair medians, then global medians.

### Models

- Three candidates per target: a zone-pair median **baseline**, **ridge regression**, and
  **LightGBM** with zone IDs as categorical features. Including weak baselines makes the
  comparison in MLflow meaningful and proves the final model adds value.
- **L1 objective** for LightGBM, because the success measure is mean absolute error and fares
  have long tails (airport flat fares, tolls).
- **Recency weighting** (half-life 30 days) so that after a pricing change the retrained model
  adapts to the newest month instead of averaging it away.
- **Ranges from validation residuals** (10th and 90th percentiles): simple, calibrated on data
  the model did not train on, and checked on the test set (interval coverage).
- **Explanations** from exact SHAP values (LightGBM `pred_contrib`), grouped into plain-language
  factors. They are computed only for interactive requests; batch scoring turns them off
  (`params={"explain": false}`) because they cost far more than the prediction.

### Lifecycle and AIOps

- **DVC pipeline as CI.** Seven stages with declared dependencies, parameters and outputs;
  `dvc repro` re-runs only what changed. Changing the monitored month re-runs two stages;
  changing the training window re-runs four. `dvc.lock` pins the exact data, code and
  parameters of the last run.
- **params.yaml is the single control surface.** Automated retraining changes the pipeline only
  by editing params.yaml and committing it, so every automatic retrain is an auditable git
  commit, not a hidden side effect.
- **MLflow for tracking and registry.** Each training run logs parameters, metrics of every
  candidate (nested runs), the git commit and dirty flag, a fingerprint of the training data,
  feature importance, data quality and feature reports, params.yaml, evaluation plots, and the
  model with signature and input example.
- **Promotion by alias.** `@champion` is what serves; `@previous` is kept for rollback. A new
  version is promoted only if it passes the acceptance criteria and is at least as accurate as
  the champion on the same test set. Rollback is an alias swap.
- **Serving with MLflow, hot reload.** `mlflow models serve` exposes the pyfunc model over REST.
  A small supervisor polls the registry and restarts it when `@champion` moves, so retraining and
  rollback reach production with no manual step.
- **Separate FastAPI backend.** The UI needs more than prediction (zones, feedback, status, jobs,
  rollback, alerts), and the rubric requires the UI and the inference engine to be independent
  blocks connected by configurable REST calls.
- **Job queue plus host worker.** The backend never runs the pipeline itself. It queues jobs
  (from the console or from alerts) and a worker next to the repository executes them. This
  keeps the backend container small and fast and the pipeline reproducible from git.

### Monitoring

- **Prometheus metrics everywhere**: backend (traffic, latency, errors, predicted values,
  model-server latency/errors, feedback, jobs), model server (up, version, reloads, crashes),
  MLflow server, host (node-exporter), plus pipeline results exported as gauges at scrape time.
- **Alerts** for service health (down, error rate, latency, CPU, disk) and ML health (data drift,
  live accuracy from rider feedback, failed pipeline stage). Drift and accuracy alerts close the
  loop by queueing retraining.
- **Grafana** shows everything in one dashboard, embedded in the Pipeline Console, so an
  operator does not need to switch between tools.

### Security

- Administrative endpoints require an API key (constant-time comparison); public endpoints need
  none. Secrets live in `.env`, which git ignores.
- The frontend serves HTTPS (self-signed for the local deployment); containers run as a
  non-root user; the project folder is mounted read-only into the backend.
- No personal data is collected: predictions store only zones, time and fares.

### Software design

- Object-oriented services in the backend (one class per external dependency: `ModelClient`,
  `RegistryClient`, `Store`, `ZoneService`, `PipelineStatus`), a Strategy interface for model
  candidates (`Predictor`), and functional, stateless pipeline stages.
- Custom exception hierarchies (`FareCastError`, `APIError`) mapped to clear HTTP statuses and
  user-facing messages; every stage logs to console and `logs/farecast.log`.
- PEP 8 enforced by ruff and black; docstrings on every module and public function.

## 4. Deployment

| Where | What | Why |
|---|---|---|
| Host (Ubuntu VM) | DVC pipeline, Spark, retraining worker, git repository | needs Java, the data and git history |
| Docker Compose | MLflow, model server, backend, frontend, Prometheus, Alertmanager, Grafana, node-exporter | identical environments, one-command start |

Cloud platforms are not used. Everything runs on one machine; Spark's `master` and the service
URLs are configuration, so the same code could run distributed.

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Drift thresholds too strict or too loose for real data | thresholds in params.yaml; manual "Retrain on newest data" button; drift report shows every statistic |
| A retrained model is worse | promotion gate compares with the champion on the same test set; rollback in one click |
| Model server restarting during a swap | backend returns a clear 503 message; the frontend asks the user to retry |
| Library version mismatch between training and serving | exact pins in requirements files; the model logs its own requirements |
| VM memory | Spark driver memory and sample sizes are parameters |
