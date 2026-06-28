"""
utils/exceptions.py — Custom Application Exceptions
=====================================================
Defines a clean exception hierarchy for the Medical Chatbot backend.

Why custom exceptions?
    - Separates domain-level errors from generic Python exceptions.
    - Allows Flask error handlers to catch and serialize specific error
      types into consistent JSON responses automatically.
    - Follows the Liskov Substitution Principle — each subclass can be
      caught either by its own type or by AppError generically.

Hierarchy:
    AppError (base)
    ├── ValidationError   (400)
    ├── AuthenticationError (401)
    ├── AuthorizationError  (403)
    ├── NotFoundError       (404)
    ├── ConflictError       (409)
    └── ServiceError        (503)

Usage:
    from utils.exceptions import ValidationError

    if not email:
        raise ValidationError("Email field is required.", field="email")
"""

from http import HTTPStatus
from typing import Optional


class AppError(Exception):
    """
    Base exception for all application-level errors.

    Attributes:
        message     (str):  Human-readable error description.
        status_code (int):  HTTP status code to return to the client.
        errors      (list): Optional list of field-level validation details.
    """

    def __init__(
        self,
        message: str = "An unexpected application error occurred.",
        status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR,
        errors: Optional[list] = None,
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.status_code: int = status_code
        self.errors: Optional[list] = errors

    def to_dict(self) -> dict:
        """Serialize the exception to a dict for JSON response construction."""
        return {
            "message":     self.message,
            "status_code": self.status_code,
            "errors":      self.errors,
        }


class ValidationError(AppError):
    """
    Raised when incoming request data fails validation.
    HTTP 400 Bad Request.

    Args:
        message (str):           Human-readable validation summary.
        field   (str, optional): Name of the specific field that failed.
        errors  (list):          List of field-level error dicts.
    """

    def __init__(
        self,
        message: str = "Validation failed.",
        field: Optional[str] = None,
        errors: Optional[list] = None,
    ) -> None:
        # Build a structured error list when a specific field is named
        if field and not errors:
            errors = [{"field": field, "message": message}]
        super().__init__(
            message=message,
            status_code=HTTPStatus.BAD_REQUEST,
            errors=errors,
        )


class AuthenticationError(AppError):
    """
    Raised when authentication fails (missing/invalid/expired token).
    HTTP 401 Unauthorized.
    """

    def __init__(
        self,
        message: str = "Authentication failed. Please log in again.",
    ) -> None:
        super().__init__(message=message, status_code=HTTPStatus.UNAUTHORIZED)


class AuthorizationError(AppError):
    """
    Raised when a user lacks permission to access a resource.
    HTTP 403 Forbidden.
    """

    def __init__(
        self,
        message: str = "You do not have permission to perform this action.",
    ) -> None:
        super().__init__(message=message, status_code=HTTPStatus.FORBIDDEN)


class NotFoundError(AppError):
    """
    Raised when a requested resource does not exist in the database.
    HTTP 404 Not Found.

    Args:
        resource (str): Name of the resource type (e.g., "User", "Report").
    """

    def __init__(
        self,
        resource: str = "Resource",
        message: Optional[str] = None,
    ) -> None:
        super().__init__(
            message=message or f"{resource} not found.",
            status_code=HTTPStatus.NOT_FOUND,
        )


class ConflictError(AppError):
    """
    Raised when a resource already exists and cannot be created again.
    HTTP 409 Conflict.
    """

    def __init__(
        self,
        message: str = "A resource with the given details already exists.",
    ) -> None:
        super().__init__(message=message, status_code=HTTPStatus.CONFLICT)


class ServiceError(AppError):
    """
    Raised when a downstream service (ML model, external API) is unavailable.
    HTTP 503 Service Unavailable.
    """

    def __init__(
        self,
        service: str = "Service",
        message: Optional[str] = None,
    ) -> None:
        super().__init__(
            message=message or f"{service} is temporarily unavailable.",
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        )
