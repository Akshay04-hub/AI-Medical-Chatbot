"""
utils/response_helper.py — Standardized API Response Builder
=============================================================
Provides a single APIResponse class with static factory methods
to ensure every API endpoint returns a consistent JSON envelope:

    {
        "success": true | false,
        "message": "Human-readable description",
        "data":    { ... } | null,
        "errors":  [ ... ] | null
    }

Usage:
    from utils.response_helper import APIResponse

    # Success
    return APIResponse.success(data={"token": "..."}, message="Login successful")

    # Error
    return APIResponse.error(message="Invalid credentials", status_code=401)

    # Paginated list
    return APIResponse.paginated(
        data=records,
        total=200,
        page=1,
        per_page=20,
        message="Records fetched"
    )
"""

from typing import Any, Optional
from flask import jsonify
from http import HTTPStatus


class APIResponse:
    """
    Static factory for Flask JSON responses.

    Principle: Single Responsibility — only constructs HTTP responses.
    All methods return a Flask Response object ready to be returned from a view.
    """

    # -----------------------------------------------------------------------
    # Success Responses
    # -----------------------------------------------------------------------

    @staticmethod
    def success(
        data: Any = None,
        message: str = "Request successful.",
        status_code: int = HTTPStatus.OK,
    ):
        """
        Return a 2xx JSON response.

        Args:
            data        (Any):  Payload to include (dict, list, str, etc.)
            message     (str):  Human-readable success message.
            status_code (int):  HTTP status code (default 200).

        Returns:
            flask.Response
        """
        payload = {
            "success": True,
            "message": message,
            "data":    data,
            "errors":  None,
        }
        return jsonify(payload), status_code

    @staticmethod
    def created(data: Any = None, message: str = "Resource created successfully."):
        """Shortcut for 201 Created responses."""
        return APIResponse.success(
            data=data, message=message, status_code=HTTPStatus.CREATED
        )

    @staticmethod
    def paginated(
        data: Any,
        total: int,
        page: int,
        per_page: int,
        message: str = "Data fetched successfully.",
        status_code: int = HTTPStatus.OK,
    ):
        """
        Return a paginated list response with metadata.

        Args:
            data     (Any):  The page of records.
            total    (int):  Total number of records across all pages.
            page     (int):  Current page number (1-indexed).
            per_page (int):  Records per page.
        """
        payload = {
            "success":    True,
            "message":    message,
            "data":       data,
            "errors":     None,
            "pagination": {
                "total":       total,
                "page":        page,
                "per_page":    per_page,
                "total_pages": (total + per_page - 1) // per_page,
            },
        }
        return jsonify(payload), status_code

    # -----------------------------------------------------------------------
    # Error Responses
    # -----------------------------------------------------------------------

    @staticmethod
    def error(
        message: str = "An unexpected error occurred.",
        errors: Optional[list] = None,
        status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR,
    ):
        """
        Return a 4xx / 5xx JSON error response.

        Args:
            message     (str):  Human-readable error description.
            errors      (list): Optional list of field-level validation errors.
            status_code (int):  HTTP status code.

        Returns:
            flask.Response
        """
        payload = {
            "success": False,
            "message": message,
            "data":    None,
            "errors":  errors,
        }
        return jsonify(payload), status_code

    @staticmethod
    def bad_request(message: str = "Bad request.", errors: Optional[list] = None):
        """400 Bad Request."""
        return APIResponse.error(
            message=message, errors=errors, status_code=HTTPStatus.BAD_REQUEST
        )

    @staticmethod
    def unauthorized(message: str = "Unauthorized. Please log in."):
        """401 Unauthorized."""
        return APIResponse.error(
            message=message, status_code=HTTPStatus.UNAUTHORIZED
        )

    @staticmethod
    def forbidden(message: str = "Forbidden. You do not have permission."):
        """403 Forbidden."""
        return APIResponse.error(
            message=message, status_code=HTTPStatus.FORBIDDEN
        )

    @staticmethod
    def not_found(message: str = "Resource not found."):
        """404 Not Found."""
        return APIResponse.error(
            message=message, status_code=HTTPStatus.NOT_FOUND
        )

    @staticmethod
    def conflict(message: str = "Resource already exists."):
        """409 Conflict."""
        return APIResponse.error(
            message=message, status_code=HTTPStatus.CONFLICT
        )

    @staticmethod
    def internal_error(message: str = "Internal server error."):
        """500 Internal Server Error."""
        return APIResponse.error(
            message=message,
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR
        )
