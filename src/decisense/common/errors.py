"""Application errors. Each maps to one HTTP status and one stable error code."""

from __future__ import annotations

from typing import Any


class DeciSenseError(Exception):
    code = "internal_error"
    status_code = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(DeciSenseError):
    code = "not_found"
    status_code = 404


class InvalidRequestError(DeciSenseError):
    code = "invalid_request"
    status_code = 400


class UploadRejectedError(DeciSenseError):
    """The uploaded file failed validation (type, size, structure)."""

    code = "upload_rejected"
    status_code = 422


class UploadTooLargeError(DeciSenseError):
    code = "upload_too_large"
    status_code = 413


class AuthenticationError(DeciSenseError):
    code = "unauthenticated"
    status_code = 401


class ConflictError(DeciSenseError):
    code = "conflict"
    status_code = 409


class RateLimitedError(DeciSenseError):
    code = "rate_limited"
    status_code = 429
