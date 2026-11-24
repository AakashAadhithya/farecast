# FareCast architecture

FareCast is built from independent blocks that talk only through REST APIs, files and the
model registry. The figure shows them in three layers: the **offline pipeline** that turns raw
trip records into a registered model, the **online services** that answer riders, and the
**monitoring loop** that watches both and triggers retraining. Which course topic each block
follows is listed in [course_alignment.md](course_alignment.md).

```mermaid
flowchart LR
    subgraph OFFLINE["Offline pipeline (host, DVC)"]
        TLC[("NYC TLC<br/>monthly Parquet")]
        DL[download]
        VAL["validate<br/>(Spark + Great Expectations)"]
        FEAT["featurize<br/>(Spark)"]
        INC["prepare_incoming<br/>(Spark)"]
        TR["train<br/>(MLflow autolog)"]
        EV["evaluate<br/>challenger vs champion"]
        DR[drift]
        DVCR[("DVC remote<br/>data + models")]
        TLC --> DL --> VAL --> FEAT --> TR --> EV --> DR
        VAL --> INC --> DR
        FEAT -.-> DR
        TR -.-> DVCR
    end

    subgraph REG["Experiment tracking"]
        MLF[("MLflow server<br/>runs + registry<br/>@champion / @challenger / @previous")]
    end

    subgraph ONLINE["Online services (Docker Compose)"]
        FE["Frontend<br/>Streamlit: estimator,<br/>pipeline console, manual"]
        BE["Backend<br/>FastAPI REST API<br/>SQLite: feedback, jobs<br/>Data Docs"]
        MS["Model server<br/>mlflow models serve<br/>+ hot reload, smoke test,<br/>auto rollback"]
    end

    subgraph MON["Monitoring"]
        PR[("Prometheus<br/>metrics + alert rules")]
        AM[Alertmanager]
        GR[Grafana]
        NE[node-exporter]
    end

    WK["Retraining worker<br/>(host)"]
    USER((Rider /<br/>operator))

    TR -- "log run, register version, @challenger" --> MLF
    EV -- "move @champion / @previous" --> MLF
    MS -- "load models:/farecast@champion" --> MLF
    USER --> FE
    FE -- "REST /api/v1/* (BACKEND_URL)" --> BE
    BE -- "POST /invocations" --> MS
    BE -- "alias lookup, run -> version, rollback" --> MLF
    BE -. "reads reports/, dvc.yaml" .-> OFFLINE
    PR -- scrape --> BE & MS & MLF & NE
    PR --> AM -- "webhook: DataDriftDetected" --> BE
    GR --> PR
    WK -- "claim job (REST)" --> BE
    WK -- "dvc exp run -S, git commit" --> OFFLINE
```

A plain-text version for viewers that do not render Mermaid:

```
            +-------------------- Offline pipeline (DVC on the host) ---------------------+
 NYC TLC -> | download -> validate(Spark+GE) -> featurize(Spark) -> train -> evaluate -> drift |
            |                     \-> prepare_incoming(Spark) -----------------------/       |
            +-------------------------------|----------------|-------------------|---------+
                              log + register @challenger   move @champion     reports/*.json
                                            v                v                   |
                                      +--------------------------+              |
                                      |  MLflow tracking/registry |<-+          |
                                      +--------------------------+  |          |
                                                 ^ load @champion   | aliases  |
 Rider -> Frontend (Streamlit) --REST--> Backend (FastAPI) --REST--> Model server (smoke test)
                                      |  ^  \______________________reads________/
                     webhook (drift)  |  | claim jobs
 Prometheus -> Alertmanager ----------+  +---- Retraining worker --> dvc exp run -S, git commit
     ^ scrapes backend (:18000), model server, MLflow, node-exporter;  Grafana reads Prometheus
```

## Blocks

| Block | Technology | Responsibility | Talks to |
|---|---|---|---|
| download | Python, requests | Fetch monthly yellow-taxi Parquet files and the zone lookup from the TLC site; retries, atomic writes, skips files already present | TLC website |
| validate | Apache Spark, Great Expectations | Enforce one schema across years, set Flex Fare trips (payment_type 0) aside as out of scope, apply 10 data quality rules, drop exact duplicates, fail if a month rejects more than the gate of its in-scope rows; then a Great Expectations checkpoint on a sample of the clean output (hard suite stops the pipeline, soft suite warns) and Data Docs | data/raw → data/interim, reports/data_docs |
| featurize | Apache Spark | Broadcast-join zones to boroughs, split train/valid/test by time, compute zone-pair and borough-pair medians on the training split only, sample to training size | data/interim → data/processed |
| prepare_incoming | Apache Spark | Sample the month being monitored, separately, so changing it never retrains | data/interim → incoming.parquet |
| train | LightGBM, scikit-learn, MLflow | Train three candidates per target (MLflow autolog plus manual logging), log each as a nested run, pick the lowest validation error, package both targets as one pyfunc model that returns its training run ID, register a new version with the `@challenger` alias | MLflow |
| evaluate | MLflow | Load `@challenger`, score the held-out test week, check acceptance criteria, compare with `@champion` on the same week, move `@champion`/`@previous` | MLflow registry |
| drift | SciPy, NumPy, MLflow | PSI per feature, KS on targets, and the error increase of the model in service (`@champion`, compared with its own test error from the registry tags) on the new month, against a recency-weighted training baseline; thresholds calibrated on normal 2024 weeks | MLflow registry, reports/ |
| MLflow server | MLflow 3 | Experiment tracking, artifact store, model registry with aliases | pipeline, model server, backend |
| Model server | `mlflow models serve` + supervisor | Serve `@champion` over REST; poll the registry and hot-swap when the alias moves; smoke-test each new champion and roll back automatically if it fails; export serving metrics | MLflow, Prometheus |
| Backend | FastAPI, SQLite | Validate requests, call the model server, report which version answered (from `model_run_id`), store predictions/feedback, expose pipeline status, queue jobs, receive alerts, serve Data Docs, export metrics on port 18000 | model server, MLflow REST, reports/ |
| Frontend | Streamlit | Estimator, pipeline console, user manual; calls only the backend REST API (`BACKEND_URL`), sends a per-session `X-Client-Id` | backend only |
| Prometheus | Prometheus 2.53 | Scrape all services every 5 s, evaluate recording and alert rules | all exporters, Alertmanager |
| Alertmanager | Alertmanager 0.27 | Route alerts to the backend webhook (with the API key) | backend |
| Grafana | Grafana 11 | Near-real-time dashboard of service, model, drift, pipeline and host metrics (7 commandments of plotting) | Prometheus |
| Retraining worker | Python | Claim jobs from the backend, run each as `dvc exp run -S`, commit params.yaml and dvc.lock, `dvc push` | backend, DVC, git |

## Key flows

**Prediction.** Browser → Streamlit page → `POST /api/v1/predict` (backend validates zone
IDs, time, passengers) → `POST /invocations` on the model server with the four raw fields → the
pyfunc model builds features with the same code used in training, predicts fare and duration,
adds ranges and SHAP explanations and its own `model_run_id` → the backend looks up which
registry version that run is (cached), stores the prediction and returns it. Typical latency:
under 100 ms.

**Automatic retraining.** A new month is set as `incoming_month` (`dvc exp run -S
data.incoming_month=...`) → only `prepare_incoming` and `drift` re-run →
`reports/drift.json` says `drift_detected: true` → the backend exports `farecast_drift_detected 1`
→ Prometheus fires `DataDriftDetected` after 30 s → Alertmanager posts to `/api/v1/alerts` →
backend queues one `retrain` job (deduplicated) → the worker runs `dvc exp run -S
data.train_months=[...]` and commits params.yaml and dvc.lock → train registers a new version
as `@challenger` → evaluate promotes it to `@champion` only if it beats the champion → the model
server sees the alias change, reloads and smoke-tests the new version → the next drift check,
now against the new window, clears the alert.

**Rollback.** Manual: console → `POST /api/v1/model/rollback` (API key) → backend swaps the
`@champion` and `@previous` aliases through the MLflow REST API → the model server reloads the
previous version within its 30-second polling interval. Automatic: if the smoke test of a new
champion fails, the model server moves `@champion` back to the version it was serving and
restarts it (`farecast_model_server_rollbacks_total`).

## Loose coupling

- The frontend knows only the backend's base URL (`BACKEND_URL`) plus the addresses of the tools
  it links to (`GRAFANA_URL`, `MLFLOW_URL`, `PROMETHEUS_URL`, `BACKEND_PUBLIC_URL`), all
  environment variables. The backend knows only the model server URL and the MLflow URL. Any
  block can move or be replaced without code changes.
- The backend does not import the ML code. It reads pipeline results from files and the
  registry through REST, and the model through its HTTP API.
- The deployable model is self-contained: features, predictors and lookup tables travel
  inside the MLflow model, so the model server needs no project code or data.
