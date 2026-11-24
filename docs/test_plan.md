# FareCast test plan

## 1. Scope and objectives

The tests show that (a) each component behaves as specified in docs/lld.md, (b) the components
work together, from raw TLC files to a served prediction, and (c) the system meets the
acceptance criteria in section 5. Out of scope: load testing beyond the latency criterion,
browser compatibility beyond current Chrome and Firefox, and the accuracy of TLC's own data.

## 2. Strategy

| Level | What | Tool | Data |
|---|---|---|---|
| Unit | feature transform, predictors, explanations, metrics, drift statistics, params editing, stage tracking, worker job logic | pytest | synthetic trips in the TLC schema, generated in memory |
| Integration | Spark validate and featurize on Parquet files; MLflow pyfunc save → load → predict, signature enforcement | pytest + local Spark + MLflow | synthetic TLC Parquet files written to a temp folder |
| Backend API | every endpoint, validation errors, authentication, job queue, alert webhook, metrics, error mapping | pytest + FastAPI TestClient | fake model server and registry |
| Acceptance | accuracy criteria on the real test week, data quality gate, backend latency | pytest | reports of the last real pipeline run |
| System (manual) | full stack in Docker: estimate, feedback, drift → alert → retrain → hot reload, rollback | checklist in section 6 | real TLC data |

Why synthetic data for automated tests: the suite must run in about 30 seconds without
downloading 500 MB. `tests/fixtures/synthetic_tlc.py` reproduces the TLC column names and types
(including the 2024→2025 type change and the new fee column), realistic fare/time structure, and
deliberately bad rows of every kind the validator rejects.

Running: `make test` runs everything, writes `reports/junit.xml`, and generates
`docs/test_report.md` with counts of passed/failed/skipped tests. Style checks: `make lint`.

## 3. Environment

Ubuntu 26.04 VM (arm64) or any Linux with Python 3.11, Java 17 and the pinned
`requirements.txt`. Spark runs in local mode (`local[2]` in tests).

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
| U15 | set incoming month | worker params edit | value updated, month added, comments kept |
| U16 | roll training window | retraining policy | window = newest N months up to incoming; idempotent |
| U17 | invalid month | input validation | ConfigError |
| U18 | missing parameter | configuration errors | ConfigError naming the key |
| U19 | stage tracking | pipeline monitoring | success and failure records with rows, throughput, short error |
| U20 | drift baseline weighting | drift after retraining | baseline resampled with training recency weights |
| W01 | ingest-month job | worker | params updated, `dvc repro` run |
| W02 | retrain job | worker | training window rolled forward |
| W03 | failed repro / unknown job | worker error handling | PipelineJobError |
| I01 | validate rejects bad rows | data quality | each injected defect rejected under its rule; clean rows pass all rules |
| I02 | schema change between years | data engineering | 2024 and 2025 files produce identical schemas; 2025 fee kept |
| I03 | missing required column | schema check | DataValidationError |
| I04 | featurize | data engineering | non-empty splits, test strictly after train, artifacts saved |
| I05 | pyfunc round trip | packaging | reloaded MLflow model predicts raw requests |
| I06 | signature check | packaging | wrong column names rejected |
| I07 | explain parameter | packaging | `params={"explain": false}` honoured |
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
| B13 | metrics | monitoring | request, prediction, drift, pipeline and test-MAE metrics exposed |
| B14 | model client errors | error handling | timeout → 503, model 4xx → 422, malformed → 502 |
| A01 | accuracy criteria | AC-1, AC-2, AC-3 | real test metrics meet params.yaml targets |
| A02 | backend latency | AC-4 | p95 < 500 ms over 200 requests |
| A03 | data quality gate | AC-5 | every month's reject rate ≤ gate |

## 5. Acceptance criteria

The release is accepted when all of the following hold:

| ID | Criterion | How it is verified |
|---|---|---|
| AC-1 | Test-week fare MAE ≤ `evaluate.max_fare_mae` | A01, evaluate stage gate |
| AC-2 | Test-week duration MAE ≤ `evaluate.max_duration_mae` | A01, evaluate stage gate |
| AC-3 | Fare range covers ≥ `evaluate.min_interval_coverage` of actual fares | A01, evaluate stage gate |
| AC-4 | Backend p95 latency for predict < 500 ms | A02; `SlowPredictions` alert in production |
| AC-5 | No month rejects more than `validate.max_reject_rate` of rows | A03, validate stage gate |
| AC-6 | All executed automated tests pass | docs/test_report.md |
| AC-7 | System checklist (section 6) completed without failure | manual |

## 6. System test checklist (manual, full stack)

| # | Step | Expected |
|---|---|---|
| S1 | `make up`, open http://localhost:8080 | page loads; area pickers filled |
| S2 | Estimate Times Sq → JFK at 17:30 | fare, range, time and "Why this price" shown in under a second |
| S3 | Type an unknown area, press Estimate | inline message "Choose a pickup area from the list." |
| S4 | Report an actual fare | confirmation with the error; Grafana *Feedback in window* increases |
| S5 | `docker compose stop model-server`, estimate | friendly "starting up or unavailable" message; `ModelServerNotServing` fires after 2 min |
| S6 | Restart it; Pipeline console | graph shows every stage green with durations and throughput |
| S7 | Console: monitor 2025-01 | job queued → worker runs prepare_incoming + drift only |
| S8 | If drift detected | `DataDriftDetected` firing in Prometheus; retrain job appears with source `alert:DataDriftDetected` |
| S9 | Worker finishes retrain | new MLflow run with git commit tag; new version promoted or rejected with reason; served version changes in Grafana within 30 s if promoted |
| S10 | Console: Roll back | previous version serving within a minute |
| S11 | https://localhost:8443 | app served over TLS (self-signed warning expected) |

## 7. Reporting

`make test` regenerates docs/test_report.md (counts and per-test results). System test results
are recorded by hand in the same file under "System tests" before submission.
