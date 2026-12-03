# AI Use Disclosure

**Project:** FareCast: NYC Taxi Fare and Trip-Time Estimator with Drift-Aware Retraining  
**Course:** DA3408 AIOps  
**Student:** Aakash Aadhithya (DA24B028)

## Overview

I made extensive use of AI tools while working on this project, mainly to help with planning, development, debugging, and documentation. Since the project involved several technologies and components, AI was a major part of my development process. However, I was involved in making the project decisions, setting up the environment, running the implementation, testing the results, and reviewing the outputs.

This document outlines the AI tools I used, the parts of the project they helped develop, the work I carried out myself, and how I verified the final implementation.

## Tools Used

| Tool | How I Used It |
|---|---|
| Claude (claude.ai, Anthropic) | I used Claude during the initial planning stages to explore the problem statement, prepare the project proposal, and plan the architecture based on the course requirements and evaluation rubric. I also used it to generate the initial project structure, review the completed repository, and create documentation to help me understand the implementation. |
| Claude Code (Anthropic), through VS Code on Ubuntu VM | I primarily used Claude Code during development. It helped write and modify the source code, configuration files, tests, and documentation. I also used it to run the pipeline and services, identify and fix errors, generate the LaTeX report and its tables, and prepare commits. |

## AI Contributions to the Project

A significant portion of the project's code and documentation was generated with AI assistance. This included the initial implementation and subsequent modifications across most of the repository.

The main areas where AI assistance was used include:

- **ML Pipeline (`src/farecast/`):** Spark-based data validation, Great Expectations suites, feature engineering, model training, evaluation, drift detection, and the retraining worker.
- **Backend and Frontend:** FastAPI backend (`backend/`), model-server supervisor (`model_server/`), and Streamlit frontend (`frontend/`).
- **Configuration and Infrastructure:** `dvc.yaml`, `params.yaml`, `MLproject`, Dockerfiles, `docker-compose.yml`, and Prometheus, Alertmanager, and Grafana configurations.
- **Testing and Scripts:** Test suite (`tests/`) and supporting scripts in `scripts/`.
- **Documentation and Reporting:** Project documentation in `docs/`, README, and the LaTeX report in `report/main.tex`. The report tables are generated using saved execution outputs through `report/make_tables.py`.

AI-generated code was not treated as automatically correct. I ran the implementation, reviewed the outputs, and made further changes whenever issues were identified.

## Work I Carried Out Myself

Alongside the AI assistance, I was actively involved throughout the project:

- Selected FareCast as the final project idea from the proposed options and submitted the project proposal.
- Set up the development environment myself, including the UTM Ubuntu VM, Docker, Conda, VS Code, and Claude Code. I also increased the VM memory to 16 GB after encountering memory limitations during an earlier run with 12 GB.
- Executed the complete pipeline using real NYC TLC trip data covering 31.5 million trips from January–June 2024 and January–March 2025.
- Ran the application services, tested the system, and carried out the drift detection, alerting, retraining, promotion, and rollback rehearsal.
- Made project decisions during development, including keeping the implementation aligned with the concepts and tools covered in DA3408, switching the frontend to Streamlit, adjusting the VM resources, and retaining the Flex Fare scope rule.
- Examined execution outputs from MLflow, Grafana, the console, and generated reports to check whether the system was behaving as expected.
- Identified issues during execution and used AI assistance to investigate and correct them.

## Testing and Verification

I verified the implementation through actual execution and testing rather than relying only on the generated code.

The following checks were carried out:

- **Automated testing:** All 97 unit, integration, backend, frontend, and acceptance tests passed. The results are documented in `docs/test_report.md`.
- **Code quality:** Ran `ruff` and `black` checks.
- **End-to-end execution:** Executed the complete pipeline on real NYC TLC data. The resulting outputs are available in `reports/` and `report/sources/`.
- **Report verification:** The report tables are generated from saved execution outputs using `report/make_tables.py`, ensuring that the reported values are linked to actual run results.
- **System behaviour:** Performed a live rehearsal covering drift detection, alert generation, automatic retraining, model promotion, and rollback. The execution timeline is available in `report/sources/rehearsal_timeline.txt`.

## Data and Other Sources

The project also relied on the following external resources:

- **NYC Taxi and Limousine Commission:** Public TLC Trip Record Data — https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- **DA3408 Course Repository:** https://github.com/sudarsun/DA3408. The project's components and their relationship to the course material are documented in `docs/course_alignment.md`.
- **Open-source libraries:** The dependencies and their respective versions are listed in `requirements.txt`.

## Responsibility

Although AI tools contributed substantially to the development of this project, I take responsibility for the final submission. I have reviewed the code and documentation, executed and tested the implementation, and worked towards understanding how the different components function and interact.

I am also responsible for explaining the project's architecture, implementation, and results during the viva.
