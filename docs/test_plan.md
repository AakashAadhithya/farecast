# FareCast test plan

## 1. Scope and objectives

The tests show that (a) each component behaves as specified in docs/lld.md, (b) the components
work together, from raw TLC files to a served prediction, and (c) the system meets the
acceptance criteria in section 5. Out of scope: load testing beyond the latency criterion,
browser compatibility beyond current Chrome and Firefox, and the accuracy of TLC's own data.

## 2. Strategy

| Level | What | Tool | Data |
|---|---|---|---|
| Unit | feature transform, predictors, explanations, metrics, drift statistics and calibration, stage tracking, champion/challenger promotion, environment files, autolog switch, worker job commands (`dvc exp run -S`), model-server smoke test and automatic rollback | pytest | synthetic trips in the TLC schema, generated in memory; registry and HTTP faked |
| Integration | Spark validate (scope rule, duplicates) and featurize on Parquet files; Great Expectations checkpoint and Data Docs; MLflow pyfunc save → load → predict, signature enforcement, `model_run_id` | pytest + local Spark + Great Expectations + MLflow | synthetic TLC Parquet files written to a temp folder |
| Backend API | every endpoint, validation errors, authentication, job queue, alert webhook, metrics (separate port, Summaries, client label), Data Docs, run → version lookup, error mapping | pytest + FastAPI TestClient | fake model server and registry |
| Frontend | each Streamlit page: estimator end to end, error messages, feedback, console graph/quality/drift, operator key, rollback, manual, navigation; the REST client | pytest + `streamlit.testing.v1.AppTest` | faked API client |
| Acceptance | accuracy criteria on the real test week, data quality gate and hard expectations, backend latency | pytest | reports of the last real pipeline run |
| System (manual) | full stack in Docker: estimate, feedback, drift → alert → retrain → smoke test → hot reload, rollback | checklist in section 6 | real TLC data |

Why synthetic data for automated tests: the suite must run in about 30 seconds without
downloading 500 MB. `tests/fixtures/synthetic_tlc.py` reproduces the TLC column names and types
(including the 2024→2025 type change, the nullable 2025 passenger count and the new fee column),
realistic fare/time structure, Flex Fare trips (5% in 2024, 15% in 2025) with the same null
columns as the real files, a few exact duplicates, and deliberately bad rows of every kind the
validator rejects.

Running: `make test` runs everything, writes `reports/junit.xml`, and generates
`docs/test_report.md` with counts of passed/failed/skipped tests. Style checks: `make lint`.

## 3. Environment

Ubuntu 26.04 VM (arm64) or any Linux with the Conda environment from `environment.yml`
(Python 3.11, Java 17, the pinned `requirements.txt`). Spark runs in local mode (`local[2]` in
tests). Tests never bind the backend metrics port (`METRICS_PORT=0`) and never create files in
the working directory.

## 4. Test cases

| ID | Test | Requirement checked | Expected result |
|---|---|---|---|
| U01 | feature columns in order | model input contract | exactly FEATURES columns, one row per request, no NaN |
| U02 | time and airport features | feature correctness | hour, weekday, holiday and airport flags correct for known dates/zones |
| U03 | unseen pair falls back | robustness | unseen zone pair gets borough/global medians, never NaN |
| U04 | timezone-aware input | time handling | 21:30 UTC becomes 17:30 New York |
| U05 | missing request column | input validation | FeatureError |
| U06 | contributions sum (baseline, ridge) | explanation correctness | base + Σ contributions = prediction |
| U07 | LightGBM SHAP additive | explanation correctness | base + Σ SHAP = prediction; factor groups present |
| U08 | LightGBM beats baseline | model value | lower MAE than zone-pair median |
| U09 | unknown candidate/target | configuration errors | TrainingError |
| U10 | output contract | serving contract | all output columns; low ≤ estimate ≤ high; minimums; valid JSON explanation |
| U11 | explanations can be skipped | batch performance | same estimates, empty explanations |
| U12 | regression metrics | metric correctness | MAE, RMSE, coverage match hand calculations |
| U13 | PSI of identical data | drift statistic | ≈ 0 |
| U14 | PSI detects shift | drift statistic | > 0.2 for a one-σ shift |
| U18 | missing parameter | configuration errors | ConfigError naming the key |
| U19 | stage tracking | pipeline monitoring | success and failure records with rows, throughput, short error |
| U20 | drift baseline weighting | drift after retraining | baseline resampled with training recency weights |
| U21 | challenger alias check | champion/challenger | RegistryError if `@challenger` is not the version just trained |
| U22 | better challenger promoted | promotion rule | old champion → `@previous`, challenger → `@champion`, `@challenger` removed; `test_fare_mae` and `test_duration_mae` tags set |
| U23 | worse challenger rejected | promotion rule | `@champion` unchanged, `@challenger` kept on the rejected version |
| U24 | drift calibration helpers | threshold calibration | weekly blocks vs rest give KS/PSI in range; limits rounded up |
| U25 | environment files | reproducibility | environment.yml and python_env.yaml carry requirements.txt's pins; no `-r`/`-e`; MLproject uses `PYTHONPATH=src` |
| U26 | autolog switch | experiment tracking | sklearn and LightGBM autolog on with `log_models=False, log_datasets=False, silent=True`; off when disabled |
| U27 | params.yaml layout | DVC experiments | no full-line comment directly after a list (DVC's `-S` rewrite would drop it) |
| U28 | drift scores the champion | drift on the model in service | `models:/farecast/<champion version>` loaded; test MAEs from its tags; version recorded |
| U29 | no champion yet | drift fallback | local model and metrics.json used, recorded as such |
| U30 | registry outage | drift error handling | RegistryError, no silent fallback |
| W01 | ingest-month job | worker (DVC experiments) | `dvc exp run --name job-1-ingest_month -S data.incoming_month="2025-01"`; worker does not edit params.yaml |
| W02 | new month | worker | `-S data.available_months=[...]` added |
| W03 | retrain job | retraining policy | `-S data.train_months=[newest N months up to incoming]`; no `-S` when already current |
| W04 | run pipeline with git | worker | no `-S`; commit of params.yaml + dvc.lock, then `dvc push`; no recovery after success |
| W05 | failures | worker error handling | invalid month, unknown job type, failed experiment → PipelineJobError |
| W06 | invalid month | input validation | ConfigError for malformed months |
| W07 | detached HEAD | worker git safety | job refused with a clear message; nothing runs |
| W08 | uncommitted params.yaml | worker git safety | job refused; the uncommitted edit is kept |
| W09 | job dies mid-experiment | worker recovery | params.yaml, dvc.lock and deleted tracked reports restored from HEAD, back on the starting branch, `dvc checkout --force` run |
| W10 | orphaned jobs | worker restart | jobs still `running` are marked `failed` with "worker restarted"; others untouched |
| W11 | orphans before the first claim | worker restart | cleanup runs before the first claim, retried until the backend answers |
| M01 | smoke test passes | post-deployment check | HTTP 200, expected run ID, plausible fare, fast |
| M02 | smoke test failures (4 cases) | post-deployment check | wrong run ID (old process), fare out of range, HTTP 500, malformed answer fail |
| M03 | slow answer | post-deployment check | latency over the limit fails |
| M04 | automatic rollback | release safety | `@champion` back to the old version, old version restarted, rollback counter +1 |
| M05 | no rollback without history | release safety | first start and passing deploys never move aliases |
| I01 | validate rejects bad rows | data quality | each injected defect rejected under its rule; clean rows pass all rules; payment_type not written |
| I02 | schema change between years | data engineering | 2024 and 2025 files produce identical schemas; 2025 fee kept |
| I03 | missing required column | schema check | DataValidationError |
| I04 | featurize | data engineering | non-empty splits, test strictly after train, artifacts saved |
| I05 | pyfunc round trip | packaging, traceability | reloaded MLflow model predicts raw requests and returns its `model_run_id` |
| I06 | signature check | packaging | wrong column names rejected |
| I07 | explain parameter | packaging | `params={"explain": false}` honoured |
| I08 | Flex Fare scope and duplicates | data quality | Flex Fare rows counted as out of scope (not rejected); duplicates dropped and counted; reject rate on in-scope rows; without the scope rule they inflate the rate |
| I09 | expectations checkpoint | data validation | clean output passes `trips_hard`; broken zone/fare fails it; tight soft bound only warns; Data Docs built |
| B01 | health | API | status ok, model server up |
| B02 | zones | API | zones listed; 264/265 excluded |
| B03 | predict | API | estimate, range, explanation, model version, request ID |
| B04 | local time sent to model | API | offset converted before calling the model |
| B05 | invalid inputs (4 cases) | API validation | 422 naming the field |
| B06 | model down | error handling | 503 with a friendly message |
| B07 | feedback | API | error computed, live MAE updated; 404 unknown ID; 422 implausible fare |
| B08 | admin auth | security | 401 without/with wrong key; header and Bearer accepted |
| B09 | job queue lifecycle | pipeline control | queue → 409 duplicate → claim → 204 empty → complete |
| B10 | drift alert | automated retraining | one retrain job per alert; repeats and other alerts create none |
| B11 | rollback | model management | champion and previous swapped |
| B12 | pipeline status | console | DAG edges from dvc.yaml, stage status, drift report, data window |
| B13 | metrics | monitoring | counters, histograms, Summaries (`_sum`/`_count`), per-client counter (session ID or IP), refreshed pipeline gauges incl. the Flex Fare share per month; no `/metrics` on the API |
| B14 | model client errors | error handling | timeout → 503, model 4xx → 422, malformed → 502 |
| B15 | version from the answering run | traceability | `model_version` follows the served `model_run_id`, not the alias |
| B16 | run → version lookup | traceability | one `model-versions/search?filter=run_id='…'` call per run, then cached |
| B17 | metrics port | monitoring | `start_http_server` serves the metrics on `METRICS_PORT` |
| B18 | stale gauge labels | monitoring | a feature that leaves the drift report leaves the metrics |
| B19 | Data Docs | data validation | `/data-docs/` 404 before validate, HTML after |
| B20 | import side effects | packaging | importing `farecast_api.main` creates no files in the working directory |
| F01 | estimator form | UI | zones listed (searchable); a message asks for both areas |
| F02 | estimate end to end | UI | one REST call with zone IDs, NYC time and passengers; fare, time, ranges, "Why this price" chart, model version |
| F03 | API error | UI error handling | readable message, no result |
| F04 | feedback form | UI | missing fare explained; feedback sent; confirmation with the error |
| F05 | console | pipeline visualisation | DAG coloured by status with durations and rows/s; failed stage reported; data quality with out-of-scope, duplicates and expectations; PSI chart; drift reasons |
| F06 | console actions | security, pipeline control | job buttons need the operator key; month job and rollback sent with the key |
| F07 | manual page | user manual | docs/user_manual.md shown |
| F08 | navigation | UI | app opens on the estimator |
| F09 | REST client | loose coupling, error handling | `X-Client-Id` on every call, `X-API-Key` on admin calls, friendly messages for 401/422/connection/500 |
| F10 | pipeline graph builder | pipeline visualisation | DOT with edges, status colours, durations and error tooltips |
| F11 | console over HTTPS | security | with `FRONTEND_TLS` the Grafana dashboard is a link, not an iframe |
| A01 | accuracy criteria | AC-1, AC-2, AC-3 | real test metrics meet params.yaml targets |
| A02 | backend latency | AC-4 | p95 < 500 ms over 200 requests |
| A03 | data quality gate | AC-5 | every month's reject rate ≤ gate |

U15–U17 tested the old params editor; they were retired when the worker moved to
`dvc exp run -S` (W01–W06 cover the same behaviour).

## 5. Acceptance criteria

The release is accepted when all of the following hold:

| ID | Criterion | How it is verified |
|---|---|---|
| AC-1 | Test-week fare MAE ≤ `evaluate.max_fare_mae` | A01, evaluate stage gate |
| AC-2 | Test-week duration MAE ≤ `evaluate.max_duration_mae` | A01, evaluate stage gate |
| AC-3 | Fare range covers ≥ `evaluate.min_interval_coverage` of actual fares | A01, evaluate stage gate |
| AC-4 | Backend p95 latency for predict < 500 ms | A02; `SlowPredictions` alert in production |
| AC-5 | No month rejects more than `validate.max_reject_rate` of its in-scope rows | A03, validate stage gate |
| AC-6 | All executed automated tests pass | docs/test_report.md |
| AC-7 | System checklist (section 6) completed without failure | manual |
| AC-8 | Every month passes the hard expectation suite (`trips_hard`) | A03, validate stage (Great Expectations checkpoint) |

## 6. System test checklist (manual, full stack)

| # | Step | Expected |
|---|---|---|
| S1 | `make up`, open http://localhost:8501 | Estimate a trip page loads; area lists filled |
| S2 | Estimate Times Sq → JFK at 17:30 | fare, range, time and "Why this price" shown in under a second |
| S3 | Press Estimate without choosing areas | message "Choose both a pickup and a drop-off area from the lists." |
| S4 | Report an actual fare | confirmation with the error; Grafana *Feedback in window* increases |
| S5 | `docker compose stop model-server`, estimate | friendly "starting up or unavailable" message; `ModelServerNotServing` fires after 2 min |
| S6 | Restart it; Pipeline console | graph shows every stage green with durations and throughput; data quality table and Open Data Docs work |
| S7 | Console: check 2025-01 for drift | job queued → worker runs `dvc exp run -S data.incoming_month="2025-01"`, which re-runs prepare_incoming + drift only |
| S8 | If drift detected | `DataDriftDetected` firing in Prometheus; retrain job appears with source `alert:DataDriftDetected` |
| S9 | Worker finishes retrain | new MLflow run with git commit tag and autologged candidate runs; new version registered as `@challenger`, then promoted or rejected with reason |
| S10 | If promoted | model server log "Smoke test of vN passed"; served version changes in Grafana within 30 s |
| S11 | Console: Roll back | previous version serving within a minute |
| S12 | http://localhost:8000/data-docs/ | Great Expectations Data Docs with one hard and one soft validation per month |

## 7. Reporting

`make test` regenerates docs/test_report.md (counts and per-test results). System test results
are recorded by hand in the same file under "System tests" before submission.
