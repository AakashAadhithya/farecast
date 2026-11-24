# Course alignment (DA3408)

FareCast uses the concepts and tools taught in DA3408 (course material:
https://github.com/sudarsun/DA3408). This page maps each component to the lecture, exercise or
assignment it follows, lists what was replaced to match the course, what was kept although the
course does not teach it, and which course tools are deliberately not used.

## 1. Component → course material

| Component | What FareCast does | Follows |
|---|---|---|
| Git + Conda | code in git; `environment.yml` (Python 3.11, Java 17 from conda-forge, pinned pip packages) recreates the environment | Module 1, Lecture 1 lab (Git + Conda/Mamba reproducible environment) |
| DVC pipeline | `dvc.yaml` with 7 stages, `dvc repro`, `dvc.lock`, local DVC remote, `dvc push` | Lecture 2 (DVC), Lecture 11 (DVC for CI) |
| DVC experiments | every worker job is `dvc exp run --name job-<id>-<type> -S key=<value>` | Lecture 11 (DVC for CI: experiments, `-S` parameter overrides) |
| Spark ETL | validate, featurize and prepare_incoming are Spark jobs: explicit schema casts, broadcast join of the zone table, time split, sampling | Lecture 7 (Apache Spark overview and ETL) |
| Data cleaning | null fields, exact duplicates (`dropDuplicates()`), timestamp rules; Flex Fare trips set aside as out of scope | Assignment A3 (cleaning steps: filter nulls, remove duplicates, format timestamps) |
| Data validation | Great Expectations checkpoint after the validate stage: `trips_hard` (stops the pipeline) and `trips_soft` (warns) suites, Data Docs | Module 2, Lecture 3 (Data quality with Great Expectations) |
| Experiment tracking | MLflow runs with nested candidate runs; `mlflow.sklearn.autolog` and `mlflow.lightgbm.autolog` plus manual logging (git commit, data fingerprint, reports, plots) | Lecture 3 (Tracking via MLflow, MLflow deep dive), MLflow Exercise 1 |
| MLflow Project | `MLproject` + `python_env.yaml` with explicit dependencies; `mlflow run . -e train` | MLflow Exercise 2 (package and run an MLflow Project) |
| Model packaging | pyfunc model with signature and input example; the output carries `model_run_id` | MLflow Exercise 3, Module 4 (pyfunc and signatures, traceable answers) |
| Model registry | every new version gets `@challenger`; evaluate compares it with `@champion` on the test week; `@previous` for rollback | MLflow Exercise 4, Lecture 10 MLflow serving deck (aliases champion/challenger) |
| Model serving | `mlflow models serve -m models:/farecast/<champion>` behind a supervisor that restarts it when the alias moves | Lecture 10 (MLflow serving), MLflow Exercise 5, Module 4 §4.5 (promotion = alias + restart) |
| Post-deployment smoke test | after each new champion: HTTP 200, served `model_run_id` = champion's run, fare in range, latency < 2 s; automatic rollback on failure | Module 4 learning outcome 8 and §6.6 (release safety nets); §4.5 (verify the version, not just /ping) |
| REST API | FastAPI backend with Pydantic validation, OpenAPI docs, contract tests with bad input | Module 4 (REST API serving), Lecture 10 REST API exercise |
| Instrumentation | Counters, Gauges, Histograms and Summaries (`_sum`/`_count`); a client label (Streamlit session ID or source IP); metrics on their own port with `start_http_server` | Lecture 9 (Monitoring via Prometheus), course `Monitoring/ai_app.py`, Assignment A4 §2A |
| Alerting | Prometheus recording and alert rules, Alertmanager webhook to the backend | Lecture 9, course `Monitoring/sample_rules.yml` and `sample_alertmanager.yml` |
| Infrastructure metrics | node-exporter scraped next to the application | Assignment A4 §2B |
| Dashboard | Grafana dashboard following the 7 commandments: description on every panel, axis labels, explicit units and linear scale, legends for 2+ series, Okabe-Ito colour-blind-safe palette, a reading guide from health down to infrastructure | Assignment A4 §2D and §6 (Seven Commandments) |
| Web front end | Streamlit multipage app: estimator, pipeline console, user manual | Assignment A4 §1 (Streamlit application) |
| Containers | one image per service; multi-stage Dockerfiles (builder venv → slim runtime, non-root user); Docker Compose | Lectures 4-5 (Dockerization), Module 3, Lecture 1 (multi-stage builds) |

## 2. What was replaced, and why

| Before | Now | Why |
|---|---|---|
| nginx serving hand-written HTML/CSS/JS (estimator, console, manual) | Streamlit app (`frontend/`) | The course builds application front ends in Streamlit (A4). The app stays a separate block that reaches the system only through the REST API at `BACKEND_URL`. Side effect: nginx also served HTTPS; Streamlit serves HTTP (it has a built-in `server.sslCertFile` option if TLS is needed, and a reverse proxy would be the production choice). |
| A custom Prometheus collector (`GaugeMetricFamily` computed at scrape time) on `/metrics` of the API | Plain `Gauge`s refreshed every 5 s by a background thread; metrics served by `start_http_server` on port 18000 | This is how the course instruments an app (`ai_app.py`): plain metric objects and a separate exporter port. Summaries and a per-client counter were added for the same reason. |
| `params_editor.py` editing params.yaml with ruamel.yaml before `dvc repro` | `dvc exp run -S key=<value>` | DVC's own experiment mechanism (Lecture 11) changes the parameters, keeps params.yaml's comments, runs only the affected stages and records the experiment. The worker still commits params.yaml and dvc.lock afterwards. |
| Promotion compared the freshly trained local model with the champion | The new version gets `@challenger`; evaluate loads `models:/farecast@challenger` and compares it with `@champion` | The champion/challenger alias workflow from the MLflow lecture and Module 4. |
| Model version reported from the champion alias | Version found from the `model_run_id` the model returns | Module 4: a served answer should say which model produced it; the alias can move while an old process is still answering. |

## 3. What was kept although the course does not teach it

| Kept | Why there is no course equivalent |
|---|---|
| SQLite job queue in the backend + a worker process on the host | Needed to close the loop alert → retrain: Alertmanager can only call a webhook, and the pipeline (Spark, DVC, git, 500 MB of data) must run next to the repository, not inside the small backend container. The queue also deduplicates retrain requests. |
| ruff and black | Automatic PEP 8 checks required by the evaluation guideline's coding-style criterion (`make lint`). |
| pytest | The test framework behind the test plan and the generated test report (unit, integration, API, frontend with Streamlit's `AppTest`, acceptance). |
| LightGBM | A modelling choice, not an operations tool: the best of the three candidates on this tabular problem. MLflow autolog supports it (`mlflow.lightgbm.autolog`). |

## 4. Course tools deliberately not used

| Tool | Why not |
|---|---|
| Feast (feature store) | The feature transform is packaged inside the MLflow pyfunc model, so training and serving share one definition; there is no separate online feature lookup to serve. |
| Ray (Ray Core, Ray Data, Ray Serve) | Spark already covers the ETL; serving is done with MLflow serving, so a second distributed framework would add a cluster without a new capability. |
| Kubernetes / KServe (minikube) | Not required by the evaluation rubric; Docker Compose on one VM is enough for the services. |
| Spark standalone cluster | Possible by setting `spark.master` in params.yaml, but the pip `pyspark` package ships no `sbin` start scripts and the VM has 11 GB of memory, so Spark runs in local mode. |
