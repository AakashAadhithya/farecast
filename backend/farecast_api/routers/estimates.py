"""Endpoints used by riders: zones, predictions and feedback."""

from __future__ import annotations

import json
import time
import uuid
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Request

from farecast_api.errors import InvalidInputError, NotFoundError
from farecast_api.logging_config import configure_logging
from farecast_api.metrics import (
    FEEDBACK,
    PREDICT_RUNTIME,
    PREDICTED_DURATION,
    PREDICTED_FARE,
    PREDICTIONS,
)
from farecast_api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    PredictRequest,
    PredictResponse,
    Range,
    Zone,
)

router = APIRouter(prefix="/api/v1", tags=["estimates"])
logger = configure_logging()
NEW_YORK = ZoneInfo("America/New_York")


@router.get("/zones", response_model=list[Zone], summary="List taxi zones")
def list_zones(request: Request) -> list[dict]:
    """All 263 NYC taxi zones with their borough, sorted by borough then name."""
    return request.app.state.zones.all()


@router.post("/predict", response_model=PredictResponse, summary="Estimate fare and trip time")
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    """Estimate the fare (before tip) and duration of a trip, with a range and the main factors."""
    with PREDICT_RUNTIME.time():  # Summary: _sum = total seconds, _count = calls
        return _predict(body, request)


def _predict(body: PredictRequest, request: Request) -> PredictResponse:
    state = request.app.state
    start = time.perf_counter()
    pickup = state.zones.get(body.pickup_zone_id)
    dropoff = state.zones.get(body.dropoff_zone_id)

    when = body.pickup_datetime
    if when.tzinfo is not None:  # the model expects New York local time without an offset
        when = when.astimezone(NEW_YORK).replace(tzinfo=None)
    record = {
        "pickup_zone_id": body.pickup_zone_id,
        "dropoff_zone_id": body.dropoff_zone_id,
        "pickup_datetime": when.strftime("%Y-%m-%dT%H:%M:%S"),
        "passenger_count": body.passenger_count,
    }
    out = state.model_client.predict([record])[0]
    try:
        factors = json.loads(out.get("explanation") or "[]")
    except ValueError:
        factors = []

    # The model names its own training run; the registry turns that into a version number.
    # Falls back to the champion alias for models that do not report a run.
    run_id = out.get("model_run_id") or None
    version = state.registry.version_for_run(run_id) or state.registry.champion_version()
    prediction_id = uuid.uuid4().hex
    state.store.save_prediction(
        prediction_id, record, out["fare_estimate"], out["duration_estimate"], version
    )
    PREDICTIONS.labels(model_version=version or "unknown").inc()
    PREDICTED_FARE.observe(out["fare_estimate"])
    PREDICTED_DURATION.observe(out["duration_estimate"])
    logger.info(
        "Prediction %s: %s -> %s fare=%.2f duration=%.1f (model v%s, run %s)",
        prediction_id,
        body.pickup_zone_id,
        body.dropoff_zone_id,
        out["fare_estimate"],
        out["duration_estimate"],
        version,
        run_id,
    )
    return PredictResponse(
        prediction_id=prediction_id,
        fare=Range(estimate=out["fare_estimate"], low=out["fare_low"], high=out["fare_high"]),
        duration=Range(
            estimate=out["duration_estimate"], low=out["duration_low"], high=out["duration_high"]
        ),
        fare_baseline=out.get("fare_baseline", 0.0),
        explanation=factors,
        pickup_zone=f"{pickup['name']}, {pickup['borough']}",
        dropoff_zone=f"{dropoff['name']}, {dropoff['borough']}",
        model_version=version,
        model_run_id=run_id,
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )


@router.post("/feedback", response_model=FeedbackResponse, summary="Report the actual fare")
def feedback(body: FeedbackRequest, request: Request) -> FeedbackResponse:
    """Record what a trip really cost. This ground truth feeds the live accuracy monitor."""
    state = request.app.state
    prediction = state.store.get_prediction(body.prediction_id)
    if prediction is None:
        raise NotFoundError("Unknown prediction ID", body.prediction_id)
    if body.actual_fare > 10 * max(prediction["fare_estimate"], 10):
        raise InvalidInputError("The reported fare is implausibly high for this trip")
    fare_err = abs(body.actual_fare - prediction["fare_estimate"])
    dur_err = (
        abs(body.actual_duration_min - prediction["duration_estimate"])
        if body.actual_duration_min is not None
        else None
    )
    feedback_id = state.store.save_feedback(
        body.prediction_id, body.actual_fare, body.actual_duration_min, fare_err, dur_err
    )
    FEEDBACK.inc()
    live = state.store.live_mae(state.settings.live_mae_window)
    return FeedbackResponse(
        feedback_id=feedback_id,
        fare_error=round(fare_err, 2),
        live_fare_mae=round(live["fare_mae"], 3) if live["fare_mae"] is not None else None,
        feedback_count=live["count"],
    )
