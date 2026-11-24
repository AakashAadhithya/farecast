# FareCast architecture

FareCast is built from independent blocks that talk only through REST APIs, files and the
model registry. The figure shows them in three layers: the **offline pipeline** that turns raw
trip records into a registered model, the **online services** that answer riders, and the
**monitoring loop** that watches both and triggers retraining.

```mermaid
flowchart LR
    subgraph OFFLINE["Offline pipeline (host, DVC)"]
        TLC[("NYC TLC<br/>monthly Parquet")]
        DL[download]
        VAL["validate<br/>(Spark)"]
        FEAT["featurize<br/>(Spark)"]
        INC["prepare_incoming<br/>(Spark)"]
        TR[train]
        EV["evaluate<br/>+ promotion gate"]
        DR[drift]
        DVCR[("DVC remote<br/>data + models")]
        TLC --> DL --> VAL --> FEAT --> TR --> EV --> DR
        VAL --> INC --> DR
        FEAT -.-> DR
        TR -.-> DVCR
    end

    subgraph REG["Experiment tracking"]
        MLF[("MLflow server<br/>runs + registry<br/>@champion / @previous")]
    end

    subgraph ONLINE["Online services (Docker Compose)"]
        FE["Frontend<br/>nginx: estimator,<br/>pipeline console, manual"]
        BE["Backend<br/>FastAPI REST API<br/>SQLite: feedback, jobs"]
        MS["Model server<br/>mlflow models serve<br/>+ hot-reload supervisor"]
    end

    subgraph MON["Monitoring"]
        PR[("Prometheus<br/>metrics + alert rules")]
        AM[Alertmanager]
        GR[Grafana]
        NE[node-exporter]
    end

    WK["Retraining worker<br/>(host)"]
    USER((Rider /<br/>operator))

    TR -- "log run, register version" --> MLF
    EV -- "set @champion alias" --> MLF
    MS -- "load models:/farecast@champion" --> MLF
    USER --> FE
    FE -- "REST /api/v1/*" --> BE
    BE -- "POST /invocations" --> MS
    BE -- "alias lookup, rollback" --> MLF
    BE -. "reads reports/, dvc.yaml" .-> OFFLINE
    PR -- scrape --> BE & MS & MLF & NE
    PR --> AM -- "webhook: DataDriftDetected" --> BE
    GR --> PR
    WK -- "claim job (REST)" --> BE
    WK -- "edit params.yaml, dvc repro" --> OFFLINE
```

A plain-text version for viewers that do not render Mermaid:

```
            +-------------------- Offline pipeline (DVC on the host) --------------------+
 NYC TLC -> | download -> validate(Spark) -> featurize(Spark) -> train -> evaluate -> drift |
            |                     \-> prepare_incoming(Spark) ----------------------/      |
            +-------------------------------|----------------|-------------------|--------+
                                   log + register     set @champion        reports/*.json
                                            v                v                   |
                                      +--------------------------+              |
                                      |  MLflow tracking/registry |<-+          |
                                      +--------------------------+  |          |
                                                 ^ load @champion   | aliases  |
 Rider -> Frontend (nginx) --REST--> Backend (FastAPI) --REST--> Model server   |
                                      |  ^  \______________________reads________/
                     webhook (drift)  |  | claim jobs
 Prometheus -> Alertmanager ----------+  +---- Retraining worker --> edits params.yaml, dvc repro
     ^ scrapes backend, model server, MLflow, node-exporter;  Grafana reads Prometheus
```

## Blocks

| Block | Technology | Responsibility | Talks to |
|---|---|---|---|
| download | Python, requests | Fetch monthly yellow-taxi Parquet files and the zone lookup from the TLC site; retries, atomic writes, skips files already present | TLC website |
| validate | Apache Spark | Enforce one schema across years (types changed between 2024 and 2025), apply 10 data quality rules, count rejections per rule, fail the pipeline if a month's reject rate passes the gate | data/raw → data/interim |
| featurize | Apache Spark | Broadcast-join zones to boroughs, split train/valid/test by time, compute zone-pair and borough-pair medians on the training split only, sample to training size | data/interim → data/processed |
| prepare_incoming | Apache Spark | Sample the month being monitored, separately, so changing it never retrains | data/interim → incoming.parquet |
| train | LightGBM, scikit-learn, MLflow | Train three candidates per target, log each as a nested MLflow run, pick the lowest validation error, package both targets as one pyfunc model, register a new version | MLflow |
| evaluate | MLflow | Score the held-out test week, check acceptance criteria, compare with the current champion, move `@champion`/`@previous` aliases | MLflow registry |
| drift | SciPy, NumPy | PSI per feature, KS on targets, error increase on the new month; writes reports/drift.json | reports/ |
| MLflow server | MLflow 3 | Experiment tracking, artifact store, model registry with aliases | pipeline, model server, backend |
| Model server | `mlflow models serve` + supervisor | Serve `@champion` over REST; poll the registry and hot-swap when the alias moves; export serving metrics | MLflow, Prometheus |
| Backend | FastAPI, SQLite | Validate requests, call the model server, store predictions/feedback, expose pipeline status, queue jobs, receive alerts, export metrics | model server, MLflow REST, reports/ |
| Frontend | HTML/CSS/JS on nginx | Estimator, pipeline console, user manual; HTTPS; proxies `/api/` to the backend | backend only |
| Prometheus | Prometheus 2.53 | Scrape all services every 5 s, evaluate recording and alert rules | all exporters, Alertmanager |
| Alertmanager | Alertmanager 0.27 | Route alerts to the backend webhook (with the API key) | backend |
| Grafana | Grafana 11 | Near-real-time dashboard of service, model, drift, pipeline and host metrics | Prometheus |
| Retraining worker | Python | Claim jobs from the backend, edit params.yaml, run `dvc repro`, commit params and dvc.lock, `dvc push` | backend, DVC, git |

## Key flows

**Prediction.** Browser → `POST /api/v1/predict` (backend validates zone IDs, time, passengers)
→ `POST /invocations` on the model server with the four raw fields → the pyfunc model builds
features with the same code used in training, predicts fare and duration, adds ranges and SHAP
explanations → backend stores the prediction and returns it. Typical latency: under 100 ms.

**Automatic retraining.** A new month is set as `incoming_month` → `dvc repro` re-runs only
`prepare_incoming` and `drift` → `reports/drift.json` says `drift_detected: true` → the backend
exports `farecast_drift_detected 1` → Prometheus fires `DataDriftDetected` after 30 s →
Alertmanager posts to `/api/v1/alerts` → backend queues one `retrain` job (deduplicated) → the
worker rolls the training window forward, commits params.yaml, runs `dvc repro`, commits
dvc.lock → evaluate promotes the new version only if it beats the champion → the model server
sees the alias change and reloads → the next drift check, now against the new window, clears
the alert.

**Rollback.** Console → `POST /api/v1/model/rollback` (API key) → backend swaps the
`@champion` and `@previous` aliases through the MLflow REST API → the model server reloads the
previous version within its 30-second polling interval.

## Loose coupling

- The frontend knows only a base URL (`API_BASE_URL` in config.js, set from an environment
  variable when the container starts). The backend knows only the model server URL and the
  MLflow URL, both environment variables. Any block can move or be replaced without code changes.
- The backend does not import the ML code. It reads pipeline results from files and the
  registry through REST, and the model through its HTTP API.
- The deployable model is self-contained: features, predictors and lookup tables travel
  inside the MLflow model, so the model server needs no project code or data.
