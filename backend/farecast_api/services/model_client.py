"""Client for the MLflow model server (``mlflow models serve``).

The model server exposes:
    GET  /ping          200 when the model is loaded
    POST /invocations   {"dataframe_records": [...], "params": {...}} -> {"predictions": [...]}
"""

from __future__ import annotations

import time
from typing import Any

import requests

from farecast_api.errors import InvalidInputError, ModelServerError, ModelUnavailableError
from farecast_api.logging_config import configure_logging
from farecast_api.metrics import MODEL_SERVER_ERRORS, MODEL_SERVER_LATENCY

logger = configure_logging()


class ModelClient:
    """Sends trip requests to the model server and turns failures into API errors."""

    def __init__(
        self, base_url: str, timeout_s: float = 5.0, session: requests.Session | None = None
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.session = session or requests.Session()

    def ping(self) -> bool:
        try:
            return self.session.get(f"{self.base_url}/ping", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def predict(self, records: list[dict[str, Any]], explain: bool = True) -> list[dict[str, Any]]:
        """Return one output record per input record."""
        body = {"dataframe_records": records, "params": {"explain": explain}}
        start = time.perf_counter()
        try:
            resp = self.session.post(
                f"{self.base_url}/invocations", json=body, timeout=self.timeout_s
            )
        except requests.Timeout as exc:
            MODEL_SERVER_ERRORS.labels(reason="timeout").inc()
            raise ModelUnavailableError(
                "The model server did not answer in time", str(exc)
            ) from exc
        except requests.ConnectionError as exc:
            MODEL_SERVER_ERRORS.labels(reason="connection").inc()
            raise ModelUnavailableError(
                "The prediction service is starting up or unavailable. Please try again shortly.",
                str(exc),
            ) from exc
        finally:
            MODEL_SERVER_LATENCY.observe(time.perf_counter() - start)

        if 400 <= resp.status_code < 500:
            MODEL_SERVER_ERRORS.labels(reason="bad_request").inc()
            raise InvalidInputError("The model rejected the request", resp.text[:500])
        if resp.status_code >= 500:
            MODEL_SERVER_ERRORS.labels(reason="server_error").inc()
            raise ModelServerError("The model server failed to predict", resp.text[:500])
        try:
            predictions = resp.json()["predictions"]
        except (ValueError, KeyError) as exc:
            MODEL_SERVER_ERRORS.labels(reason="bad_response").inc()
            raise ModelServerError(
                "Unexpected response from the model server", resp.text[:500]
            ) from exc
        if len(predictions) != len(records):
            raise ModelServerError(
                "Model returned a different number of predictions than requested"
            )
        return predictions
