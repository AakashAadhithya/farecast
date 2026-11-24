# Where each evaluation criterion is implemented

A map from the course's *AI Application Evaluation Guideline* to the files and screens that
satisfy it. Useful for the demo and the viva. Which lecture or assignment each part follows is
in [course_alignment.md](course_alignment.md).

## Demonstration

### Web application front-end UI/UX [3]
| Criterion | Where |
|---|---|
| Intuitive for the problem | `frontend/views/estimate.py` (Streamlit): four inputs, one button, fare and time as metrics |
| Easy for non-technical users | plain-language labels, searchable area lists, date and time preset to now (New York time), passenger stepper, "Why this price" bar chart |
| Foolproof | areas chosen from lists only, passengers limited to 1-6, server-side validation with field-specific messages, feedback sanity check |
| Free of UI errors | every API error shown as a readable message (`frontend/farecast_ui/api.py`); spinner while estimating; dollar amounts escaped so Markdown never turns them into formulas |
| Look and feel | `frontend/.streamlit/config.toml`: NYC taxi yellow theme; Okabe-Ito colour-blind-safe chart colours |
| Responsive | Streamlit columns stack on narrow screens; wide layout on desktops |
| User manual | in-app **How to use** page (renders `docs/user_manual.md`) |

### ML pipeline visualization [2]
| Criterion | Where |
|---|---|
| Separate pipeline screen | `frontend/views/console.py`: pipeline graph (`st.graphviz_chart`) built from `/api/v1/pipeline/status` (parsed from `dvc.yaml`) |
| Orchestrating several tools | console buttons open MLflow, Grafana, Prometheus, the API docs and Great Expectations Data Docs, and can embed the Grafana dashboard |
| Pipeline management console | buttons to run the pipeline, check a month for drift, retrain, roll back; jobs table; operator key |
| Errors, failures, successful runs | stage status colours, error tooltips, "Recent stage runs" table, data quality and expectation results, `PipelineStageFailed` alert |
| Speed and throughput | duration and rows/s per stage (graph, table, Grafana "Pipeline" row) |

## Software engineering

### Design principle [2]
| Criterion | Where |
|---|---|
| Design document, architecture diagram, HLD | `docs/architecture.md`, `docs/hld.md` |
| OO or functional paradigm | OO services in `backend/farecast_api/services/`, Strategy pattern in `src/farecast/models/predictors.py`, functional pipeline stages |
| LLD with endpoints and I/O | `docs/lld.md` + live OpenAPI at `/docs` |
| Loose coupling via configurable REST | frontend talks only to `BACKEND_URL` (env); backend `MODEL_SERVER_URL`; backend never imports ML code |

### Implementation [2]
| Criterion | Where |
|---|---|
| Coding style | ruff + black configured in `pyproject.toml`; `make lint` passes |
| Logging | `src/farecast/logging_utils.py` (console + logs/farecast.log), backend request logging with request IDs, model-server smoke-test log |
| Exception handling | `src/farecast/exceptions.py`, `backend/farecast_api/errors.py`, global handlers in `main.py`, `ApiError` in the frontend |
| Inline documentation | module and function docstrings throughout |
| Unit tests | `tests/unit`, `tests/backend`, `tests/frontend` |

### Testing [1]
Test plan, cases and acceptance criteria: `docs/test_plan.md`; report with counts: `docs/test_report.md` (`make test`).

## AIOps implementation

### Data engineering [2]
`src/farecast/data/validate.py` (Spark: schema casts, Flex Fare scope rule, quality rules, `dropDuplicates`, gate on in-scope rows), `src/farecast/data/expectations.py` (Great Expectations hard/soft suites, Data Docs), `features/build_features.py`, `features/prepare_incoming.py` (Apache Spark). Throughput per stage in `reports/pipeline_runs.jsonl`, the console and Grafana.

### Source control and CI [2]
| Criterion | Where |
|---|---|
| CI with DVC | `dvc.yaml` (7 stages), `dvc repro`; the worker runs console and alert jobs as `dvc exp run -S` experiments |
| DVC DAG | `dvc dag`; drawn in the console |
| Git / DVC versioning | git for code and params; DVC for raw data, processed data, Data Docs and the model; local DVC remote; worker commits params.yaml and dvc.lock after every automated run |

### Experiment tracking [2]
`src/farecast/models/train.py`: MLflow autolog for scikit-learn and LightGBM plus manual logging; nested run per candidate; params, metrics (validation and test), tags (git commit, dirty flag, data fingerprint, training window, pipeline run ID), artifacts (feature importance chart and table, candidate comparison, data quality and feature reports, params.yaml, evaluation plots, model with signature and input example). Drift checks logged to the `farecast-monitoring` experiment. Registry aliases `@challenger` / `@champion` / `@previous` with validation tags.

### Exporter instrumentation and visualization [2]
`backend/farecast_api/metrics.py` (counters, histograms, Summaries, client label, gauges refreshed by a thread, `start_http_server` on port 18000), `model_server/serve.py`, MLflow `--expose-prometheus`, node-exporter; rules in `monitoring/prometheus/rules.yml`; dashboard `monitoring/grafana/dashboards/farecast-overview.json` refreshing every 10 s, following the 7 commandments (descriptions, axis labels, units, legends, Okabe-Ito palette, reading guide).

### Software packaging [2]
| Criterion | Where |
|---|---|
| MLflow APIfication | `model_server/serve.py` runs `mlflow models serve` on `models:/farecast/<champion>`, with a post-deployment smoke test |
| MLprojects | `MLproject` + `python_env.yaml` (explicit dependencies; entry points main, train, evaluate, drift) |
| FastAPI for the UI | `backend/farecast_api` |
| Dockerised frontend and backend | multi-stage `frontend/Dockerfile` (Streamlit), `backend/Dockerfile`, `model_server/Dockerfile` (+ MLflow) |
| Separate compose services | `docker-compose.yml`: frontend, backend, model-server, mlflow, prometheus, alertmanager, grafana, node-exporter |

## Guideline items beyond the rubric
| Guideline | Where |
|---|---|
| Reproducibility via commit hash + MLflow run ID | `git_commit` tag on every training run; `models/model_info.json`; `model_run_id` in every answer; `environment.yml` |
| Automated retraining | drift alert → `/api/v1/alerts` → job → worker → `dvc exp run -S` |
| Rollback | `POST /api/v1/model/rollback`, console button; automatic rollback after a failed smoke test |
| Data quality checks and monitoring | validate stage rules, scope rule, duplicates, gate; Great Expectations suites and Data Docs; `reports/data_quality.json` |
| Explainability | SHAP factor groups in every prediction |
| Security | API key (constant-time check), operator key only in the session, non-root containers, secrets in `.env`, project mounted read-only, optional HTTPS for the app (`FRONTEND_TLS=true`, self-signed; see `docs/hld.md`) |
| Environment parity | Docker images; MLproject environment; Conda `environment.yml`; pinned requirements |
