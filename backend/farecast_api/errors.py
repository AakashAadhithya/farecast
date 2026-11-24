"""API error types. Each maps to an HTTP status and a stable machine-readable code."""

from __future__ import annotations


class APIError(Exception):
    """Base class: raising one of these returns a JSON error response."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class InvalidInputError(APIError):
    status_code = 422
    code = "invalid_input"


class NotFoundError(APIError):
    status_code = 404
    code = "not_found"


class ConflictError(APIError):
    status_code = 409
    code = "conflict"


class UnauthorizedError(APIError):
    status_code = 401
    code = "unauthorized"


class ModelUnavailableError(APIError):
    """The model server is down, starting up or timing out."""

    status_code = 503
    code = "model_unavailable"


class ModelServerError(APIError):
    """The model server answered with an error."""

    status_code = 502
    code = "model_server_error"


class DataNotReadyError(APIError):
    """Files produced by the pipeline (zones, reports) are not there yet."""

    status_code = 503
    code = "data_not_ready"


class RegistryUnavailableError(APIError):
    status_code = 503
    code = "registry_unavailable"
