# FareCast low-level design

This document specifies every interface between blocks: the backend REST API used by the
frontend and the worker, the model server API used by the backend, the metrics endpoints, and
the files the pipeline exchanges. The live, generated version of the backend specification is
at `http://localhost:8000/docs` (OpenAPI).

Conventions: JSON bodies, UTF-8. Times without an offset are New York local time.
Base URL: `http://localhost:8000` from the host; the Streamlit app calls it at `BACKEND_URL`
(`http://backend:8000` inside Docker). The app sends `X-Client-Id: <per-session UUID>` on every
request; the backend uses it as the `client` label of `farecast_api_calls_total` (the source
IP is used when the header is missing).

## 1. Errors

Every error response has the same body:

```json
{"error": "invalid_input", "message": "Some inputs are not valid",
 "detail": "pickup_zone_id: Input should be less than or equal to 263", "request_id": "91afca74bf79"}
```

| HTTP | `error` | When |
|---|---|---|
| 401 | `unauthorized` | admin endpoint without a valid API key |
| 404 | `not_found` | unknown prediction or job ID |
| 409 | `conflict` | identical job already queued/running; nothing to roll back to; job not running |
| 422 | `invalid_input` | request fails validation, unknown zone, model rejected the input |
| 500 | `internal_error` | unexpected failure (logged with the request ID) |
| 502 | `model_server_error` | model server answered with an error or malformed body |
| 503 | `model_unavailable` | model server down, starting or timing out (5 s) |
| 503 | `data_not_ready` | zone lookup not downloaded yet (pipeline never ran) |
| 503 | `registry_unavailable` | MLflow registry unreachable during an admin action |

Every response carries an `X-Request-ID` header (taken from the request if present).

**Authentication.** Endpoints marked *admin* require `X-API-Key: <key>` or
`Authorization: Bearer <key>`, where the key is `FARECAST_API_KEY`.

## 2. Backend endpoints

### GET /api/v1/zones
Taxi zones for the pickers (264 "Unknown" and 265 "Outside of NYC" excluded).

Response 200: `[{"id": 132, "name": "JFK Airport", "borough": "Queens"}, ...]` sorted by borough, name.

### POST /api/v1/predict
| Field | Type | Rule |
|---|---|---|
| `pickup_zone_id` | int | 1-263, must exist in the zone lookup |
| `dropoff_zone_id` | int | 1-263, must exist in the zone lookup |
| `pickup_datetime` | ISO 8601 string | year 2015-2035; an offset (e.g. `Z`) is converted to New York time |
| `passenger_count` | int | 1-6, default 1 |

```json
{"pickup_zone_id": 230, "dropoff_zone_id": 132, "pickup_datetime": "2025-03-14T17:30:00", "passenger_count": 1}
```
Response 200:
```json
{"prediction_id": "073fa7b29bb94321869aafe82de20dba",
 "fare": {"estimate": 71.4, "low": 64.9, "high": 80.2},
 "duration": {"estimate": 58.0, "low": 46.5, "high": 74.0},
 "fare_baseline": 21.6,
 "explanation": [{"factor": "Route and distance", "impact": 46.1}, {"factor": "Time of day", "impact": 3.2}],
 "pickup_zone": "Times Sq/Theatre District, Manhattan", "dropoff_zone": "JFK Airport, Queens",
 "model_version": "4", "model_run_id": "9dd57c96faac491c8454ce70560b05f4", "latency_ms": 48.2}
```
`fare` is US dollars before tip; `duration` is minutes; `explanation` lists at most four factor
groups by absolute impact in dollars; `fare_baseline` + impacts ≈ `fare.estimate`.
`model_run_id` is the MLflow run that trained the model which answered (returned by the model
itself); `model_version` is the registry version of that run, looked up once per run with
`GET /api/2.0/mlflow/model-versions/search?filter=run_id='<id>'` and cached (falls back to the
`@champion` version for models that do not report a run).
Errors: 422, 503 `model_unavailable`, 502, 503 `data_not_ready`.

### POST /api/v1/feedback
| Field | Type | Rule |
|---|---|---|
| `prediction_id` | string | from a previous prediction |
| `actual_fare` | float | > 0 and ≤ 1000; rejected if more than 10× the estimate |
| `actual_duration_min` | float, optional | > 0 and ≤ 600 |

Response 200: `{"feedback_id": 7, "fare_error": 1.91, "live_fare_mae": 2.34, "feedback_count": 7}`.
Errors: 404 unknown prediction, 422.

### GET /api/v1/health
Response 200: `{"status": "ok" | "degraded", "version": "1.0.0", "model_server": "up" | "down",
"model_registry": "up" | "down", "predictions": 12, "feedback": 3}`.

### GET /api/v1/model
Response 200: `{"name": "farecast", "champion": {"version": "4", "run_id": "...", "created": 1795415448127,
"tags": {"validation_status": "approved", "test_fare_mae": "2.63"}}, "previous": {...} | null,
"test_metrics": <reports/metrics.json>, "promotion": <reports/promotion.json>,
"live": {"fare_mae": 2.3, "duration_mae": null, "count": 7}}`.

### POST /api/v1/model/rollback  *(admin)*
Swaps `@champion` and `@previous`. Response 200: `{"status": "rolled_back", "champion": "3", "previous": "4"}`.
Errors: 409 no previous version, 503 registry unavailable.

### GET /api/v1/pipeline/status
Response 200:
```json
{"dag": {"nodes": [{"id": "validate", "cmd": "python -m farecast.data.validate", "status": "success",
          "last_run_at": "2026-11-23T06:19:46+00:00", "duration_s": 17.5, "rows_in": 540000,
          "throughput_rows_per_s": 30825.5, "error": null}],
         "edges": [{"from": "download", "to": "validate"}]},
 "window": {"train_months": ["2024-01", "..."], "incoming_month": "2024-06", "available_months": ["..."]},
 "data_quality": {...}, "feature_summary": {...}, "train_metrics": {...},
 "metrics": {...}, "promotion": {...}, "drift": {...}, "jobs": [<Job>, ...]}
```
Node `status`: `success`, `failed` or `never_run`. Report fields are `null` until the stage has run.

### GET /api/v1/pipeline/runs?limit=50
Most recent stage runs, newest first (1 ≤ limit ≤ 500):
`[{"pipeline_run_id": "job-3", "stage": "train", "status": "success", "started_at": "...",
"ended_at": "...", "duration_s": 144.5, "rows_in": 324547, "rows_out": 13130,
"throughput_rows_per_s": 2246.1, "error": null, "model_version": "2"}]`

### GET /api/v1/pipeline/jobs?limit=20
`[<Job>]`, newest first. **Job**: `{"id": 1, "job_type": "run_pipeline" | "ingest_month" | "retrain",
"payload": {"month": "2025-01"}, "status": "queued" | "running" | "succeeded" | "failed",
"source": "console" | "alert:DataDriftDetected", "created_at": "...", "started_at": "...",
"finished_at": "...", "message": "...", "log_tail": "..."}`

### POST /api/v1/pipeline/jobs  *(admin)*
Body: `{"job_type": "run_pipeline" | "ingest_month" | "retrain", "month": "YYYY-MM"}`
(`month` required for `ingest_month`). Response 201: `<Job>`. Errors: 409 identical job queued
or running, 422.

### POST /api/v1/pipeline/jobs/claim  *(admin, worker)*
Marks the oldest queued job `running` and returns it (200), or 204 if none is queued.

### POST /api/v1/pipeline/jobs/{id}/complete  *(admin, worker)*
Body: `{"status": "succeeded" | "failed", "message": "...", "log_tail": "..."}`. Response 200: `<Job>`.
Errors: 404, 409 if the job is not running.

### POST /api/v1/alerts  *(admin, Alertmanager webhook)*
Body: Alertmanager webhook format `{"status": "firing", "alerts": [{"status": "firing",
"labels": {"alertname": "DataDriftDetected", ...}, "annotations": {...}, "startsAt": "..."}]}`.
For each firing `DataDriftDetected` or `ModelAccuracyDegraded` alert, and if `AUTO_RETRAIN` is
on, queues one `retrain` job (deduplicated by alert name and start time).
Response 200: `{"received": 1, "jobs_created": [5]}`.

### GET /data-docs/
The Great Expectations Data Docs built by the validate stage (`reports/data_docs/`), served as
static HTML (`index.html` lists every month's hard and soft suite results). 404 with a short
text until the validate stage has run.

### Metrics: GET http://backend:18000/metrics
The backend's Prometheus metrics are served by `prometheus_client.start_http_server` on their
own port (`METRICS_PORT`, default 18000; 0 disables it), not by the API. Gauges are refreshed
from report files and the database every 5 seconds by a background thread.

| Metric | Type | Labels |
|---|---|---|
| `farecast_http_requests_total` | counter | method, endpoint, status |
| `farecast_http_request_duration_seconds` | histogram | endpoint |
| `farecast_api_calls_total` | counter | endpoint, client (X-Client-Id or source IP) |
| `farecast_request_input_bytes` | summary (`_sum`, `_count`) | endpoint (POST requests) |
| `farecast_predict_runtime_seconds` | summary (`_sum`, `_count`) | |
| `farecast_predictions_total` | counter | model_version |
| `farecast_predicted_fare_dollars`, `farecast_predicted_duration_minutes` | histogram | |
| `farecast_model_server_latency_seconds` | histogram | |
| `farecast_model_server_errors_total` | counter | reason |
| `farecast_feedback_total`, `farecast_jobs_created_total`, `farecast_alerts_received_total` | counter | job_type/source, alertname |
| `farecast_drift_detected`, `farecast_drift_psi`, `farecast_drift_ks_statistic`, `farecast_incoming_mae_increase_ratio` | gauge | feature / target |
| `farecast_model_test_mae` | gauge | target |
| `farecast_pipeline_stage_success`, `..._duration_seconds`, `..._throughput_rows_per_second` | gauge | stage |
| `farecast_live_fare_mae` (NaN without feedback), `farecast_live_feedback_count` | gauge | |
| `farecast_pipeline_jobs` | gauge | status |
| `farecast_out_of_scope_share` | gauge | month (from `reports/data_quality.json`) |

## 3. Model server API (MLflow scoring protocol)

Base URL: `MODEL_SERVER_URL` (default `http://model-server:5001`).

`GET /ping` → 200 when the model is loaded.

`POST /invocations`
```json
{"dataframe_records": [{"pickup_zone_id": 230, "dropoff_zone_id": 132,
   "pickup_datetime": "2025-03-14T17:30:00", "passenger_count": 1}],
 "params": {"explain": true}}
```
Response 200: `{"predictions": [{"fare_estimate": 71.4, "fare_low": 64.9, "fare_high": 80.2,
"duration_estimate": 58.0, "duration_low": 46.5, "duration_high": 74.0, "fare_baseline": 21.6,
"explanation": "[{\"factor\": \"Route and distance\", \"impact\": 46.1}]",
"model_run_id": "9dd57c96faac491c8454ce70560b05f4"}]}`.
The input is checked against the model signature (column names and types); a mismatch returns 400.

**Post-deployment smoke test.** After loading a new `@champion` the supervisor sends one fixed
request (Midtown → JFK, a weekday 17:30, `explain: false`) and requires: HTTP 200,
`model_run_id` equal to the run ID of the champion version in the registry, a fare between
$3 and $500, and a latency under 2 s (`SMOKE_MAX_LATENCY_S`). On failure it sets `@champion`
back to the version that was serving before, restarts it and increments
`farecast_model_server_rollbacks_total`. Without an earlier version it only logs the failure.

Metrics on port 8001: `farecast_model_server_up`, `farecast_model_server_version`,
`farecast_model_server_reloads_total`, `farecast_model_server_crashes_total`,
`farecast_model_server_registry_errors_total`, `farecast_model_server_rollbacks_total`.

## 4. Pipeline stage contracts

| Stage | Reads | Writes | Params |
|---|---|---|---|
| download | TLC website | `data/raw/trips/yellow_tripdata_YYYY-MM.parquet`, `data/raw/taxi_zone_lookup.csv` | data.available_months |
| validate | data/raw | `data/interim/trips/month=YYYY-MM/*.parquet`, `reports/data_quality.json`, `reports/data_docs/` | data.available_months, spark, validate |
| featurize | data/interim | `data/processed/{train,valid,test}.parquet`, `data/processed/feature_artifacts/`, `reports/feature_summary.json` | data.train_months, split, features, sample |
| prepare_incoming | data/interim | `data/processed/incoming.parquet` | data.incoming_month |
| train | processed sets + artifacts | `models/farecast_model/` (MLflow model), `models/model_info.json`, `reports/train_metrics.json`, MLflow run + registered version with `@challenger` | train |
| evaluate | `models:/farecast@challenger`, `@champion`, test set | `reports/metrics.json`, `reports/promotion.json`, `reports/plots/*.csv`, registry aliases, version tags `validation_status`, `test_fare_mae`, `test_duration_mae` | evaluate, train.challenger_alias |
| drift | `models:/farecast@champion` (the model in service) and its `test_fare_mae` / `test_duration_mae` tags; train (recency-weighted resample) + incoming sets. Only without a champion: local model + metrics.json | `reports/drift.json` (incl. `champion_version`, `model_source`), MLflow run in `farecast-monitoring` | data.incoming_month, train.recency_half_life_days, train.registered_model_name, evaluate.champion_alias, drift |

Processed sets (Parquet) have columns `pickup_zone_id, dropoff_zone_id, pickup_datetime,
passenger_count, trip_distance, duration_min, fare_target, month` (+ `age_days` for
train/valid/test). Every stage appends one line to `reports/pipeline_runs.jsonl`.

### Data quality report (`reports/data_quality.json`)
Totals (`total_rows_in`, `total_out_of_scope`, `total_in_scope`, `total_duplicates_removed`,
`total_rows_out`, `overall_reject_rate`, `data_docs`) and, per month: `rows_in`,
`out_of_scope_rows` and `out_of_scope_share` (Flex Fare, payment_type in
`validate.out_of_scope_payment_types`), `in_scope_rows`, `rejected_by_rule` (counts per rule),
`duplicates_removed`, `rows_out`, `reject_rate` (= 1 - rows_out / in_scope_rows, compared with
`validate.max_reject_rate`), `column_count`, `missing_optional`, and `expectations`:
`{"rows_checked", "hard": {"success", "evaluated", "passed", "failed": [...]}, "soft": {...}}`.

### Worker jobs (DVC experiments)
| Job | Command |
|---|---|
| `ingest_month` | `dvc exp run --name job-<id>-ingest_month -S data.incoming_month="YYYY-MM"` (+ `-S data.available_months=[...]` for a new month) |
| `retrain` | `dvc exp run --name job-<id>-retrain -S data.train_months=[...]` (newest `retrain.window_months` months up to the incoming month; no `-S` if unchanged) |
| `run_pipeline` | `dvc exp run --name job-<id>-run_pipeline` |

After success the worker commits params.yaml and dvc.lock and runs `dvc push` (skipped with
`--no-git`).

Orphaned jobs: when the worker starts it marks any job still `running` as `failed` with the
message "worker restarted" (a crashed worker never reports back, and a stuck `running` job would
block identical jobs, including alert-triggered retrains, as duplicates). FareCast runs one worker.

Git safety (git mode): before a job starts, the worker fails it with a clear message if HEAD
is detached or params.yaml / dvc.lock have uncommitted changes (nothing is touched). If a job
fails after starting, it restores params.yaml and dvc.lock from HEAD, checks out the branch the
job started from again, restores git-tracked reports the run deleted, and runs
`dvc checkout --force` so the data outputs match dvc.lock.

### Model features (`features/transform.py`)
Categorical: `pickup_zone_id, dropoff_zone_id, pu_borough, do_borough`. Numeric: `pickup_hour,
pickup_dow, is_weekend, is_holiday, passenger_count, pu_is_airport, do_is_airport, same_zone,
pair_median_distance, pair_median_duration, pair_median_fare, pair_log_count`.

## 5. Backend database (SQLite, `/data/farecast.db`)

| Table | Columns |
|---|---|
| predictions | id (text PK), created_at, request_json, fare_estimate, duration_estimate, model_version |
| feedback | id (PK), prediction_id (FK), created_at, actual_fare, actual_duration, fare_abs_error, duration_abs_error |
| jobs | id (PK), job_type, payload_json, status, source, dedupe_key, created_at, started_at, finished_at, message, log_tail |

## 6. Configuration (environment variables)

| Service | Variable | Default |
|---|---|---|
| backend | `MODEL_SERVER_URL`, `MLFLOW_TRACKING_URI` | `http://localhost:5001`, `http://localhost:5000` |
| backend | `FARECAST_API_KEY`, `AUTO_RETRAIN`, `METRICS_PORT` | `change-me`, `true`, `18000` |
| backend | `PROJECT_DIR`, `BACKEND_DATA_DIR`, `MODEL_TIMEOUT_S`, `LIVE_MAE_WINDOW` | `.`, `backend_data`, `5`, `200` |
| model server | `MLFLOW_TRACKING_URI`, `MODEL_NAME`, `MODEL_ALIAS`, `POLL_SECONDS`, `SERVE_WORKERS`, `SMOKE_MAX_LATENCY_S` | `farecast`, `champion`, `30`, `2` (`1` in Compose), `2` |
| frontend | `BACKEND_URL` (REST calls), `BACKEND_PUBLIC_URL` (browser links: API docs, Data Docs) | `http://localhost:8000`, `http://localhost:8000` |
| frontend | `GRAFANA_URL`, `MLFLOW_URL`, `PROMETHEUS_URL`, `MANUAL_PATH` | `http://localhost:3000`, `:5000`, `:9090`, `docs/user_manual.md` |
| frontend | `FRONTEND_TLS` (HTTPS with the self-signed certificate built into the image) | `false` |
| pipeline/worker | `MLFLOW_TRACKING_URI`, `FARECAST_API_URL`, `FARECAST_API_KEY` | `http://localhost:5000`, `http://localhost:8000` |
