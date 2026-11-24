# Where each evaluation criterion is implemented

A map from the course's *AI Application Evaluation Guideline* to the files and screens that
satisfy it. Useful for the demo and the viva.

## Demonstration

### Web application front-end UI/UX [3]
| Criterion | Where |
|---|---|
| Intuitive for the problem | `frontend/site/index.html`: four inputs, one button, result on a taxi-meter panel |
| Easy for non-technical users | plain-language labels, searchable area list, "Now" button, passenger stepper, "Why this price" |
| Foolproof | area must match the list (partial unique match accepted), date/time required, passengers clamped 1-6, server-side validation with field-specific messages, feedback sanity check |
| Free of UI errors | every API error shown as a readable message; loading state on the button |
| Look and feel | `frontend/site/assets/styles.css`: one typeface, NYC taxi palette, checker band, dark mode |
| Responsive | layouts collapse to one column under 860 px; tested at 390 px wide |
| User manual | in-app `manual.html` and `docs/user_manual.md` |

### ML pipeline visualization [2]
| Criterion | Where |
|---|---|
| Separate pipeline screen | `frontend/site/console.html`: pipeline graph drawn from `dvc.yaml` |
| Orchestrating several tools | console links MLflow, Grafana, Prometheus and the API docs, and embeds the Grafana dashboard |
| Pipeline management console | buttons to run the pipeline, monitor a month, retrain, roll back; jobs table |
| Errors, failures, successful runs | stage status colours, error text on hover, "Recent stage runs" table, `PipelineStageFailed` alert |
| Speed and throughput | duration and rows/s per stage (graph, table, Grafana "Pipeline" row) |

## Software engineering

### Design principle [2]
| Criterion | Where |
|---|---|
| Design document, architecture diagram, HLD | `docs/architecture.md`, `docs/hld.md` |
| OO or functional paradigm | OO services in `backend/farecast_api/services/`, Strategy pattern in `src/farecast/models/predictors.py`, functional pipeline stages |
| LLD with endpoints and I/O | `docs/lld.md` + live OpenAPI at `/docs` |
| Loose coupling via configurable REST | frontend `config.js` (`API_BASE_URL` from env); backend `MODEL_SERVER_URL`; backend never imports ML code |

### Implementation [2]
| Criterion | Where |
|---|---|
| Coding style | ruff + black configured in `pyproject.toml`; `make lint` passes |
| Logging | `src/farecast/logging_utils.py` (console + logs/farecast.log), backend request logging with request IDs |
| Exception handling | `src/farecast/exceptions.py`, `backend/farecast_api/errors.py`, global handlers in `main.py` |
| Inline documentation | module and function docstrings throughout |
| Unit tests | `tests/unit`, `tests/backend` |

### Testing [1]
Test plan, cases and acceptance criteria: `docs/test_plan.md`; report with counts: `docs/test_report.md` (`make test`).

## AIOps implementation

### Data engineering [2]
`src/farecast/data/validate.py`, `features/build_features.py`, `features/prepare_incoming.py` (Apache Spark).
Throughput per stage in `reports/pipeline_runs.jsonl`, the console and Grafana.

### Source control and CI [2]
| Criterion | Where |
|---|---|
| CI with DVC | `dvc.yaml` (7 stages), `dvc repro`; the worker runs it automatically for console and alert jobs |
| DVC DAG | `dvc dag`; drawn in the console |
| Git / DVC versioning | git for code and params; DVC for raw data, processed data and the model; local DVC remote; worker commits params.yaml and dvc.lock after every automated run |

### Experiment tracking [2]
`src/farecast/models/train.py`: nested run per candidate; params, metrics (validation and test), tags (git commit, dirty flag, data fingerprint, training window, pipeline run ID), artifacts (feature importance chart and table, candidate comparison, data quality and feature reports, params.yaml, evaluation plots, model with signature and input example). Drift checks logged to the `farecast-monitoring` experiment. Registry aliases `@champion` / `@previous` with validation tags.

### Exporter instrumentation and visualization [2]
`backend/farecast_api/metrics.py`, `model_server/serve.py`, MLflow `--expose-prometheus`, node-exporter; rules in `monitoring/prometheus/rules.yml`; dashboard `monitoring/grafana/dashboards/farecast-overview.json` refreshing every 10 s.

### Software packaging [2]
| Criterion | Where |
|---|---|
| MLflow APIfication | `model_server/serve.py` runs `mlflow models serve` on `models:/farecast/<champion>` |
| MLprojects | `MLproject` + `python_env.yaml` (entry points main, train, evaluate, drift) |
| FastAPI for the UI | `backend/farecast_api` |
| Dockerised frontend and backend | `frontend/Dockerfile`, `backend/Dockerfile` (+ model server, MLflow) |
| Separate compose services | `docker-compose.yml`: frontend, backend, model-server, mlflow, prometheus, alertmanager, grafana, node-exporter |

## Guideline items beyond the rubric
| Guideline | Where |
|---|---|
| Reproducibility via commit hash + MLflow run ID | `git_commit` tag on every training run; `models/model_info.json` |
| Automated retraining | drift alert → `/api/v1/alerts` → job → worker → `dvc repro` |
| Rollback | `POST /api/v1/model/rollback`, console button |
| Data quality checks and monitoring | validate stage rules + gate; `reports/data_quality.json` |
| Explainability | SHAP factor groups in every prediction |
| Security | API key, HTTPS, non-root containers, secrets in `.env` |
| Environment parity | Docker images; MLproject environment; pinned requirements |
