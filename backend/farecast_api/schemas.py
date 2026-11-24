"""Request and response models (the API contract documented in docs/lld.md).

Pydantic validates every request before any handler code runs, so handlers can trust
their inputs; invalid requests get a 422 response that names the offending field.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MIN_ZONE, MAX_ZONE = 1, 263


class PredictRequest(BaseModel):
    """A trip the user is about to take. Times are New York local time."""

    pickup_zone_id: int = Field(..., ge=MIN_ZONE, le=MAX_ZONE, examples=[161])
    dropoff_zone_id: int = Field(..., ge=MIN_ZONE, le=MAX_ZONE, examples=[132])
    pickup_datetime: datetime = Field(..., examples=["2025-03-14T17:30:00"])
    passenger_count: int = Field(1, ge=1, le=6)

    @field_validator("pickup_datetime")
    @classmethod
    def reasonable_year(cls, value: datetime) -> datetime:
        if not 2015 <= value.year <= 2035:
            raise ValueError("pickup_datetime must be between 2015 and 2035")
        return value


class Range(BaseModel):
    estimate: float
    low: float
    high: float


class Factor(BaseModel):
    factor: str
    impact: float


class PredictResponse(BaseModel):
    prediction_id: str
    fare: Range = Field(..., description="US dollars, before tip")
    duration: Range = Field(..., description="minutes")
    fare_baseline: float = Field(
        ..., description="the model's average fare before trip-specific factors"
    )
    explanation: list[Factor]
    pickup_zone: str
    dropoff_zone: str
    model_version: str | None = Field(
        ..., description="registry version that produced this answer (found from model_run_id)"
    )
    model_run_id: str | None = Field(
        None, description="MLflow training run of the model that answered"
    )
    latency_ms: float


class FeedbackRequest(BaseModel):
    """What the trip actually cost (and optionally how long it took)."""

    prediction_id: str = Field(..., min_length=8, max_length=64)
    actual_fare: float = Field(..., gt=0, le=1000)
    actual_duration_min: float | None = Field(None, gt=0, le=600)


class FeedbackResponse(BaseModel):
    feedback_id: int
    fare_error: float
    live_fare_mae: float | None
    feedback_count: int


class Zone(BaseModel):
    id: int
    name: str
    borough: str


class JobRequest(BaseModel):
    job_type: Literal["run_pipeline", "ingest_month", "retrain"]
    month: str | None = Field(None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class JobCompletion(BaseModel):
    status: Literal["succeeded", "failed"]
    message: str = ""
    log_tail: str = ""


class Job(BaseModel):
    id: int
    job_type: str
    payload: dict[str, Any]
    status: str
    source: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    message: str | None = None
    log_tail: str | None = None


class Alert(BaseModel):
    status: str
    labels: dict[str, str] = {}
    annotations: dict[str, str] = {}
    startsAt: str | None = None  # noqa: N815 (Alertmanager field name)


class AlertmanagerWebhook(BaseModel):
    """The JSON body Alertmanager POSTs to a webhook receiver."""

    status: str
    alerts: list[Alert] = []


class ErrorResponse(BaseModel):
    error: str
    message: str
    detail: str | None = None
    request_id: str | None = None
