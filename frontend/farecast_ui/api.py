"""REST client for the FareCast backend (the app's only way to reach the system).

Every request carries ``X-Client-Id`` (a per-session UUID), which the backend uses as the
``client`` label of its ``farecast_api_calls_total`` Prometheus counter. Failures become
``ApiError`` with a message that can be shown to the user as it is.
"""

from __future__ import annotations

from typing import Any

import requests

FRIENDLY = {
    401: "The operator key is missing or wrong. Enter it at the top of this page.",
    404: "That record was not found. It may have expired; please try again.",
    409: "That job is already queued or running.",
    502: "The prediction service answered with an error. Please try again in a moment.",
    503: "The prediction service is starting up or busy. Please try again in a minute.",
}


class ApiError(Exception):
    """A failed API call, with a user-facing message."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


class ApiClient:
    """Thin wrapper around the backend's /api/v1 endpoints."""

    def __init__(
        self,
        base_url: str,
        client_id: str,
        timeout_s: float = 15.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.session = session or requests.Session()
        self.session.headers.update({"X-Client-Id": client_id})

    def _call(self, method: str, path: str, api_key: str | None = None, **kwargs) -> Any:
        headers = {"X-API-Key": api_key} if api_key else {}
        try:
            resp = self.session.request(
                method, f"{self.base_url}{path}", headers=headers, timeout=self.timeout_s, **kwargs
            )
        except requests.Timeout as exc:
            raise ApiError("FareCast took too long to answer. Please try again.") from exc
        except requests.RequestException as exc:
            raise ApiError(
                "FareCast cannot be reached right now. It may be starting up; "
                "please try again in a minute."
            ) from exc
        if resp.status_code == 204:
            return None
        if resp.ok:
            return resp.json()
        try:
            body = resp.json()
        except ValueError:
            body = {}
        code, message, detail = body.get("error"), body.get("message"), body.get("detail")
        if resp.status_code == 422:
            text = f"{message or 'Some inputs are not valid'}: {detail}" if detail else message
            raise ApiError(text or "Some inputs are not valid.", 422, code)
        if resp.status_code == 409 and message:
            raise ApiError(message, 409, code)
        if resp.status_code in (503, 404) and message:
            raise ApiError(message, resp.status_code, code)
        raise ApiError(
            FRIENDLY.get(resp.status_code, f"Unexpected error from FareCast ({resp.status_code})."),
            resp.status_code,
            code,
        )

    # ---- riders --------------------------------------------------------------------
    def zones(self) -> list[dict]:
        return self._call("GET", "/api/v1/zones")

    def predict(self, trip: dict) -> dict:
        return self._call("POST", "/api/v1/predict", json=trip)

    def feedback(self, prediction_id: str, fare: float, duration: float | None) -> dict:
        body = {"prediction_id": prediction_id, "actual_fare": fare}
        if duration:
            body["actual_duration_min"] = duration
        return self._call("POST", "/api/v1/feedback", json=body)

    # ---- operators -----------------------------------------------------------------
    def health(self) -> dict:
        return self._call("GET", "/api/v1/health")

    def pipeline_status(self) -> dict:
        return self._call("GET", "/api/v1/pipeline/status")

    def pipeline_runs(self, limit: int = 20) -> list[dict]:
        return self._call("GET", "/api/v1/pipeline/runs", params={"limit": limit})

    def model(self) -> dict:
        return self._call("GET", "/api/v1/model")

    def create_job(self, job_type: str, api_key: str, month: str | None = None) -> dict:
        body = {"job_type": job_type, **({"month": month} if month else {})}
        return self._call("POST", "/api/v1/pipeline/jobs", api_key=api_key, json=body)

    def rollback(self, api_key: str) -> dict:
        return self._call("POST", "/api/v1/model/rollback", api_key=api_key)
