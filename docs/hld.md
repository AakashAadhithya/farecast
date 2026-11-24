# FareCast high-level design

## 1. Problem and success measures

Riders and dispatchers want to know, before a trip starts, roughly what a New York City yellow
taxi ride will cost and how long it will take. FareCast answers from four inputs known in advance:
pickup zone, drop-off zone, pickup date and time, passenger count. Because fares and traffic
change over time (new surcharges, seasons, events), the model must be monitored and refreshed.

| Goal | Measure | Target (params.yaml `evaluate`) |
|---|---|---|
| Useful fare estimate | MAE on the held-out test week | at most $3.50 (first real run: $2.90) |
| Useful time estimate | MAE on the held-out test week | at most 5 minutes (first real run: 4.1) |
| Honest ranges | share of actual fares inside the shown range | at least 75% (first real run: 77%) |
| Fast answers | 95th percentile latency of `/api/v1/predict` | under 500 ms |
| Self-maintenance | drift on new data triggers retraining; new model replaces old only if better | demonstrated on January 2025 |
| Reproducibility | every model traceable to a git commit and an MLflow run ID; every answer names its run | 100% |

## 2. Overall approach

The system is split into an **offline pipeline** (batch, runs on the host where the data and
git repository live) and **online services** (Docker Compose). They meet in two places only:
the MLflow model registry (models) and the `reports/` folder (pipeline results). This keeps the
heavy data stack (Java, Spark, 500 MB of data) out of the serving containers and lets each
side evolve on its own. The tools are the ones taught in DA3408; see
[course_alignment.md](course_alignment.md) for the mapping and for what was kept or left out.

## 3. Design choices and rationale

### Data

- **Real data, monthly.** NYC TLC publishes one Parquet file per month (3-4 million yellow
  trips each). Monthly arrival makes "new data" real rather than simulated, and January 2025
  contains a genuine pricing change (the Manhattan congestion relief zone fee), which gives the
  drift monitor something real to look for.
- **Spark for ingestion and features** (instead of pandas): 6 months is about 20 million rows,
  more than comfortably fits in pandas on an 11 GB VM. Spark processes it in partitions, and the
  same code scales to more months or a cluster by changing `spark.master`. Ray was the
  alternative; Spark was chosen because the work is SQL-like (filters, joins, group-bys) where
  Spark's optimiser shines.
- **Fixed schema with explicit casts.** TLC changed column types between years and added a
  column in 2025. Each file is read separately and cast to one schema, so the pipeline never
  depends on Spark's schema merging.
- **Scope before quality.** Flex Fare trips (payment_type 0, pre-arranged rather than metered)
  have no passenger count or rate code. `scripts/inspect_rejections.py` showed they are 100% of
  the rows with null fields (4.7% of January 2024, 22% of March 2025). They are set aside as
  *out of scope* first and the data quality gate is computed on in-scope rows only, so a growing
  Flex Fare share does not look like falling data quality.
- **Named quality rules, duplicates and a gate.** Each rejected row is labelled with the first
  rule it breaks, exact duplicate records are dropped (`dropDuplicates()`), and a month rejecting
  more than 30% of its in-scope rows stops the pipeline before training.
- **Great Expectations as a second line of defence.** After the clean data is written, a sample
  of each month is checked with two suites: `trips_hard` re-checks what the rules guarantee
  (columns, no nulls, zone IDs, ranges, rate codes, drop-off after pickup) and fails the stage if
  violated; `trips_soft` checks typical monthly values (mean fare, median distance, mean
  passengers) and only warns. Data Docs make the results browsable.
- **Broadcast joins** for the 265-row zone table: the large trips table is never shuffled.

### Features and leakage

- Only information known before the trip is a model input. Trip distance and duration are
  known only afterwards, so they enter as **historical medians per zone pair**, computed on the
  training split only (never on validation or test rows).
- **One transform for training and serving** (`features/transform.py`). The pyfunc model calls
  the same function on live requests, which removes training/serving skew by construction (and
  is why no separate feature store is needed).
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
  `dvc repro` re-runs only what changed. `dvc.lock` pins the exact data, code and parameters of
  the last run.
- **params.yaml is the single control surface; jobs are DVC experiments.** The worker runs every
  job as `dvc exp run -S key=<value>` (for example `-S data.incoming_month="2025-01"`). DVC
  writes the value, re-runs only the affected stages (two for a new month, four for a new
  training window) and records the experiment; the worker then commits params.yaml and dvc.lock,
  so every automatic retrain is an auditable git commit.
- **MLflow for tracking and registry.** Autologging for scikit-learn and LightGBM records each
  candidate's estimator parameters and training metrics; besides autolog, each training run
  logs the git commit and dirty flag, a fingerprint of the training data, the candidates'
  validation metrics (nested runs), feature importance, the data quality and feature reports,
  params.yaml, evaluation plots, and the model with signature and input example.
- **Champion / challenger.** Every newly registered version gets the `@challenger` alias. The
  evaluate stage loads `@challenger` and compares it with `@champion` on the same test week; the
  challenger is promoted only if it passes the acceptance criteria and is at least as accurate.
  The replaced champion keeps `@previous`, so rollback is an alias swap.
- **Traceable answers.** The model returns the MLflow run that trained it (`model_run_id`) with
  every prediction; the backend turns it into a registry version, so a reported version is
  always the one that actually answered.
- **Serving with MLflow, hot reload, smoke test.** `mlflow models serve` exposes the pyfunc
  model over REST. A small supervisor polls the registry and restarts it when `@champion` moves,
  then sends a fixed smoke request: HTTP 200, the expected `model_run_id` (not trusting `/ping`
  alone), a plausible fare and a latency under 2 s. If the check fails it moves `@champion` back
  to the version it was serving and restarts it.
- **Separate FastAPI backend.** The UI needs more than prediction (zones, feedback, status, jobs,
  rollback, alerts, Data Docs), and the rubric requires the UI and the inference engine to be
  independent blocks connected by configurable REST calls.
- **Job queue plus host worker.** The backend never runs the pipeline itself. It queues jobs
  (from the console or from alerts) and a worker next to the repository executes them. This
  keeps the backend container small and fast and the pipeline reproducible from git.

### Monitoring

- **Prometheus metrics everywhere**: backend (traffic, latency, errors, predicted values,
  model-server latency/errors, feedback, jobs, payload size and predict runtime as Summaries,
  calls per client), model server (up, version, reloads, crashes, automatic rollbacks), MLflow
  server, host (node-exporter), and the Flex Fare share per month (4.7% in January 2024, 22%
  in March 2025, the largest real change in the data). The backend serves its metrics on a
  separate port (18000) with
  `start_http_server`; pipeline results are copied into plain gauges every 5 seconds by a
  background thread.
- **Client label.** API calls are counted per client: the Streamlit session ID sent as
  `X-Client-Id`, or the source IP for other callers.
- **Drift on the model in service.** The drift stage scores `models:/farecast@champion` and
  compares its error on the new month with that version's own test error (stored as registry
  tags by the evaluate stage), so a rejected challenger never hides or fakes degradation.
- **Calibrated drift thresholds.** `scripts/drift_preview.py` measures how much the drift
  statistics move between normal 2024 weeks and sets each threshold 25% above the largest
  normal variation (PSI 0.025, KS 0.064, MAE increase 22.9%), instead of textbook values.
- **Alerts** for service health (down, error rate, latency, CPU, disk) and ML health (data drift,
  live accuracy from rider feedback, failed pipeline stage). Drift and accuracy alerts close the
  loop by queueing retraining.
- **Grafana** shows everything in one dashboard, read top to bottom from service health to
  infrastructure, following the 7 commandments of plotting (descriptions, axis labels, units,
  legends, a colour-blind-safe palette). It is embedded in the Pipeline Console.

### Front end

- **Streamlit** for the web app (estimator, pipeline console, user manual), as in the course
  assignments. It calls only the backend's REST API, so it can be replaced without touching the
  rest of the system.

### Security

- Administrative endpoints require an API key (constant-time comparison); public endpoints need
  none. Secrets live in `.env`, which git ignores. The operator key is held in the Streamlit
  session only.
- Containers run as a non-root user; the project folder is mounted read-only into the backend.
- **Optional HTTPS.** The app is served over HTTP by default. With `FRONTEND_TLS=true` (in `.env`)
  the Streamlit container serves HTTPS on the same port with a self-signed certificate generated
  when the image is built (`CN=localhost`; browsers show a warning to accept once). Streamlit's
  own `server.sslCertFile`/`server.sslKeyFile` settings are used, so no extra proxy is needed;
  for a real deployment a reverse proxy with a proper certificate would be the better choice.
  With TLS on, the console links to Grafana instead of embedding it, because a browser blocks an
  HTTP page inside an HTTPS one (mixed content).
- No personal data is collected: predictions store only zones, time and fares. Streamlit and
  Great Expectations usage statistics are switched off.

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
| Host (Ubuntu VM, Conda env from `environment.yml`) | DVC pipeline, Spark, retraining worker, git repository | needs Java, the data and git history |
| Docker Compose (multi-stage images) | MLflow, model server, backend, Streamlit frontend, Prometheus, Alertmanager, Grafana, node-exporter | identical environments, one-command start |

Cloud platforms are not used. Everything runs on one machine; Spark's `master` and the service
URLs are configuration, so the same code could run distributed.

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Drift thresholds too strict or too loose for real data | thresholds calibrated on normal weeks (`scripts/drift_preview.py`); manual "Retrain on newest data" button; drift report shows every statistic |
| A retrained model is worse | champion/challenger comparison on the same test week; rollback in one click |
| A new model is broken in serving | post-deployment smoke test with automatic rollback |
| Model server restarting during a swap | backend returns a clear 503 message; the app asks the user to retry |
| Library version mismatch between training and serving | exact pins in requirements files; the model logs its own requirements |
| VM memory | Spark driver memory (4 GB: 5 GB was OOM-killed with all services running on the 12 GB VM), sample sizes and one model-server worker are parameters; Spark spills to `data/spark_tmp` on disk |
