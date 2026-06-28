"""
api/health.py — Health Check Endpoint
=======================================
Provides a lightweight /api/v1/health endpoint that allows load balancers,
monitoring systems, and CI pipelines to verify the application is alive
and that its critical dependencies (MongoDB) are reachable.

Endpoints:
    GET /api/v1/health       → Basic liveness check
    GET /api/v1/health/ready → Readiness check (verifies MongoDB connection)
"""

import logging
from flask import Blueprint
from utils.response_helper import APIResponse
from database import mongo_connection

logger = logging.getLogger(__name__)

# Create the Blueprint — url_prefix is set during registration in api/__init__.py
health_bp = Blueprint("health", __name__)


@health_bp.route("/", methods=["GET"])
def liveness():
    """
    Liveness probe — confirms the Flask process is running.

    Returns:
        200 OK with a simple status message.
    """
    return APIResponse.success(
        data={"status": "alive"},
        message="Medical Chatbot API is running.",
    )


@health_bp.route("/ready", methods=["GET"])
def readiness():
    """
    Readiness probe — confirms Flask AND MongoDB are both healthy.

    Returns:
        200 OK if all dependencies are healthy.
        503 Service Unavailable if MongoDB is not reachable.
    """
    db_ok = mongo_connection.health_check()

    if not db_ok:
        logger.warning("Readiness check failed: MongoDB is unreachable.")
        return APIResponse.error(
            message="Service not ready: database is unavailable.",
            status_code=503,
        )

    return APIResponse.success(
        data={"status": "ready", "database": "connected"},
        message="All systems operational.",
    )
