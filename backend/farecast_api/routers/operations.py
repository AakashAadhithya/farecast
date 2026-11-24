"""Endpoints for operators: health, model info and rollback, pipeline status and jobs,
and the Alertmanager webhook that turns drift alerts into retraining jobs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, Response

from farecast_api import __version__
from farecast_api.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    RegistryUnavailableError,
)
from farecast_api.logging_config import configure_logging
from farecast_api.metrics import ALERTS_RECEIVED, JOBS_CREATED
from farecast_api.schemas import AlertmanagerWebhook, Job, JobCompletion, JobRequest
from farecast_api.security import require_api_key

router = APIRouter(prefix="/api/v1", tags=["operations"])
logger = configure_logging()
RETRAIN_ALERTS = {"DataDriftDetected", "ModelAccuracyDegraded"}


@router.get("/health", summary="Service health")
def health(request: Request) -> dict:
    """Liveness of the backend and reachability of its dependencies."""
    state = request.app.state
    model_up = state.model_client.ping()
    try:
        state.registry.version_for(state.settings.champion_alias)
        registry_up = True
    except RegistryUnavailableError:
        registry_up = False
    return {
        "status": "ok" if model_up and registry_up else "degraded",
        "version": __version__,
        "model_server": "up" if model_up else "down",
        "model_registry": "up" if registry_up else "down",
        **state.store.counts(),
    }


@router.get("/model", summary="Current model versions and test metrics")
def model_info(request: Request) -> dict:
    state = request.app.state
    try:
        champion = state.registry.version_for(state.settings.champion_alias)
        previous = state.registry.version_for(state.settings.previous_alias)
    except RegistryUnavailableError:
        champion = previous = None

    def brief(v):
        if not v:
            return None
        return {
            "version": str(v["version"]),
            "run_id": v.get("run_id"),
            "created": v.get("creation_timestamp"),
            "tags": {t["key"]: t["value"] for t in v.get("tags", [])},
        }

    return {
        "name": state.settings.model_name,
        "champion": brief(champion),
        "previous": brief(previous),
        "test_metrics": state.pipeline.report("metrics"),
        "promotion": state.pipeline.report("promotion"),
        "live": state.store.live_mae(state.settings.live_mae_window),
    }


@router.post(
    "/model/rollback",
    dependencies=[Depends(require_api_key)],
    summary="Roll back to the previous model",
)
def rollback(request: Request) -> dict:
    """Point @champion at the previous version. The model server reloads it automatically."""
    result = request.app.state.registry.rollback()
    return {"status": "rolled_back", **result}


@router.get("/pipeline/status", summary="Pipeline graph, reports and data window")
def pipeline_status(request: Request) -> dict:
    state = request.app.state
    return {**state.pipeline.summary(), "jobs": state.store.list_jobs(limit=10)}


@router.get("/pipeline/runs", summary="Recent stage runs")
def pipeline_runs(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    return request.app.state.pipeline.runs(limit=limit)


@router.get("/pipeline/jobs", response_model=list[Job], summary="Recent pipeline jobs")
def list_jobs(request: Request, limit: int = Query(20, ge=1, le=200)) -> list[dict]:
    return request.app.state.store.list_jobs(limit=limit)


@router.post(
    "/pipeline/jobs",
    response_model=Job,
    status_code=201,
    dependencies=[Depends(require_api_key)],
    summary="Queue a pipeline job",
)
def create_job(body: JobRequest, request: Request) -> dict:
    """Queue run_pipeline, retrain, or ingest_month (which needs ``month``)."""
    state = request.app.state
    payload = {}
    if body.job_type == "ingest_month":
        if not body.month:
            raise InvalidInputError("ingest_month needs a month (YYYY-MM)")
        payload["month"] = body.month
    job, created = state.store.create_job(body.job_type, payload, source="console")
    if not created:
        raise ConflictError(f"An identical job (#{job['id']}) is already {job['status']}")
    JOBS_CREATED.labels(job_type=body.job_type, source="console").inc()
    logger.info("Queued job %s (%s %s) from the console", job["id"], body.job_type, payload)
    return job


@router.post(
    "/pipeline/jobs/claim",
    response_model=None,
    dependencies=[Depends(require_api_key)],
    summary="Worker: take the next job",
)
def claim_job(request: Request) -> Response | dict:
    job = request.app.state.store.claim_next_job()
    if job is None:
        return Response(status_code=204)
    logger.info("Job %s claimed by worker", job["id"])
    return job


@router.post(
    "/pipeline/jobs/{job_id}/complete",
    response_model=Job,
    dependencies=[Depends(require_api_key)],
    summary="Worker: report a job result",
)
def complete_job(job_id: int, body: JobCompletion, request: Request) -> dict:
    store = request.app.state.store
    job = store.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Job {job_id} not found")
    if job["status"] != "running":
        raise ConflictError(f"Job {job_id} is {job['status']}, not running")
    logger.info("Job %s %s: %s", job_id, body.status, body.message)
    return store.complete_job(job_id, body.status, body.message, body.log_tail)


@router.post("/alerts", dependencies=[Depends(require_api_key)], summary="Alertmanager webhook")
def receive_alerts(body: AlertmanagerWebhook, request: Request) -> dict:
    """Queue a retraining job when a drift or accuracy alert fires (if AUTO_RETRAIN is on)."""
    state = request.app.state
    created = []
    for alert in body.alerts:
        name = alert.labels.get("alertname", "unknown")
        ALERTS_RECEIVED.labels(alertname=name).inc()
        logger.warning(
            "Alert %s is %s: %s", name, alert.status, alert.annotations.get("summary", "")
        )
        if (
            alert.status != "firing"
            or name not in RETRAIN_ALERTS
            or not state.settings.auto_retrain
        ):
            continue
        job, is_new = state.store.create_job(
            "retrain", {}, source=f"alert:{name}", dedupe_key=f"{name}:{alert.startsAt}"
        )
        if is_new:
            JOBS_CREATED.labels(job_type="retrain", source="alert").inc()
            created.append(job["id"])
    return {"received": len(body.alerts), "jobs_created": created}
