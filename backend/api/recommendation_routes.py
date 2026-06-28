"""
api/recommendation_routes.py — Standalone Recommendation API Endpoints
========================================================================
Module 4 | Medical Prediction API + Recommendation Engine

These endpoints expose the recommendation services (severity, medicine,
doctor referral) independently from the prediction pipeline.
Useful for:
    - Frontend look-ups by known disease name.
    - Testing individual services in isolation.
    - Exposing recommendation data to third-party integrations.

Blueprint:
    Name        : recommendation_bp
    URL prefix  : /api/recommend   (registered in api/__init__.py)

Endpoints:
    POST /api/recommend/severity     — Classify disease severity
    POST /api/recommend/medicine     — Get description + precautions
    POST /api/recommend/doctor       — Get specialist referral
    GET  /api/recommend/diseases     — List all known diseases (both CSVs)

Swagger-compatible docstrings are included on every route.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from flask import Blueprint, request

from utils.response_helper import APIResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------
recommendation_bp = Blueprint("recommendation", __name__)


# ---------------------------------------------------------------------------
# Lazy singleton accessors
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _severity_svc():
    from services.severity_service import SeverityService
    return SeverityService()


@lru_cache(maxsize=1)
def _medicine_svc():
    from services.medicine_service import MedicineService
    return MedicineService()


@lru_cache(maxsize=1)
def _doctor_svc():
    from services.doctor_service import DoctorService
    return DoctorService()


# ---------------------------------------------------------------------------
# Helper — validate JSON body and extract "disease" field
# ---------------------------------------------------------------------------

def _extract_disease(required: bool = True):
    """
    Parse request body and return the 'disease' string.

    Returns (disease_str, None) on success or (None, flask_response) on error.
    """
    if not request.is_json:
        return None, APIResponse.bad_request(
            "Request must be JSON. Set Content-Type: application/json."
        )

    body = request.get_json(silent=True)
    if not body or not isinstance(body, dict):
        return None, APIResponse.bad_request(
            "Request body must be a non-empty JSON object."
        )

    disease = body.get("disease", "")
    if required and (not isinstance(disease, str) or not disease.strip()):
        return None, APIResponse.bad_request(
            "Field 'disease' is required and must be a non-empty string. "
            "Example: {\"disease\": \"Heart Attack\"}"
        )

    return disease.strip() if isinstance(disease, str) else "", None


# ---------------------------------------------------------------------------
# POST /api/recommend/severity
# ---------------------------------------------------------------------------

@recommendation_bp.route("/severity", methods=["POST"])
def get_severity():
    """
    Disease Severity Classification
    ---
    tags:
      - Recommendation
    summary: Classify a known disease as MINOR or SEVERE.
    description: |
        Accepts a disease name and returns its severity level.

        **Request:**
        ```json
        { "disease": "Heart Attack" }
        ```
        **Response:**
        ```json
        {
          "success": true,
          "data": {
            "disease":   "Heart Attack",
            "severity":  "SEVERE",
            "is_severe": true,
            "source":    "mapping"
          }
        }
        ```
    consumes:
      - application/json
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [disease]
          properties:
            disease:
              type: string
              example: "Heart Attack"
    responses:
      200:
        description: Severity classification result.
      400:
        description: Missing or invalid 'disease' field.
      500:
        description: Internal service error.
    """
    disease, err = _extract_disease()
    if err:
        return err

    logger.info("[POST /api/recommend/severity] disease='%s'", disease)

    try:
        result = _severity_svc().classify(disease)
        return APIResponse.success(
            data={
                "disease":   result.disease,
                "severity":  result.level.value,
                "is_severe": result.is_severe,
                "source":    result.source,
            },
            message="Severity classification successful.",
        )
    except Exception as exc:
        logger.exception(
            "[POST /api/recommend/severity] Unexpected error: %s", exc
        )
        return APIResponse.internal_error(
            "Severity classification failed. Please try again."
        )


# ---------------------------------------------------------------------------
# POST /api/recommend/medicine
# ---------------------------------------------------------------------------

@recommendation_bp.route("/medicine", methods=["POST"])
def get_medicine():
    """
    Disease Medicine & Precaution Information
    ---
    tags:
      - Recommendation
    summary: Retrieve description, precautions, and medicine info for a disease.
    description: |
        Looks up disease metadata from the symptom_Description.csv and
        symptom_precaution.csv datasets.  The ``medicine`` field always
        returns a safe disclaimer — no fake drug names are generated.

        **Request:**
        ```json
        { "disease": "Common Cold" }
        ```
        **Response:**
        ```json
        {
          "success": true,
          "data": {
            "disease":     "Common Cold",
            "description": "A viral infection of the upper respiratory tract...",
            "precautions": [
              "drink vitamin c rich drinks",
              "take vapour",
              "avoid cold food",
              "keep fever in check"
            ],
            "medicine": "Consult physician before taking medicines.",
            "found":    true
          }
        }
        ```
    consumes:
      - application/json
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [disease]
          properties:
            disease:
              type: string
              example: "Common Cold"
    responses:
      200:
        description: Disease information retrieved successfully.
      400:
        description: Missing or invalid 'disease' field.
      500:
        description: Internal service error.
    """
    disease, err = _extract_disease()
    if err:
        return err

    logger.info("[POST /api/recommend/medicine] disease='%s'", disease)

    try:
        info = _medicine_svc().get_disease_info(disease)
        return APIResponse.success(
            data={
                "disease":     info.disease,
                "description": info.description,
                "precautions": info.precautions,
                "medicine":    info.medicine,
                "found":       info.found,
            },
            message="Disease information retrieved successfully.",
        )
    except Exception as exc:
        logger.exception(
            "[POST /api/recommend/medicine] Unexpected error: %s", exc
        )
        return APIResponse.internal_error(
            "Medicine service failed. Please try again."
        )


# ---------------------------------------------------------------------------
# POST /api/recommend/doctor
# ---------------------------------------------------------------------------

@recommendation_bp.route("/doctor", methods=["POST"])
def get_doctor():
    """
    Specialist Doctor Referral
    ---
    tags:
      - Recommendation
    summary: Get specialist referral for a severe disease.
    description: |
        Returns the appropriate medical specialist and an urgency-level
        recommendation for the supplied disease name.

        **Request:**
        ```json
        { "disease": "Tuberculosis" }
        ```
        **Response:**
        ```json
        {
          "success": true,
          "data": {
            "disease":        "Tuberculosis",
            "specialist":     "Pulmonologist",
            "recommendation": "Consult immediately. TB requires supervised multi-drug treatment.",
            "found":          true
          }
        }
        ```
    consumes:
      - application/json
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [disease]
          properties:
            disease:
              type: string
              example: "Tuberculosis"
    responses:
      200:
        description: Specialist referral retrieved successfully.
      400:
        description: Missing or invalid 'disease' field.
      500:
        description: Internal service error.
    """
    disease, err = _extract_disease()
    if err:
        return err

    logger.info("[POST /api/recommend/doctor] disease='%s'", disease)

    try:
        referral = _doctor_svc().get_referral(disease)
        return APIResponse.success(
            data={
                "disease":        referral.disease,
                "specialist":     referral.specialist,
                "recommendation": referral.recommendation,
                "found":          referral.found,
            },
            message="Specialist referral retrieved successfully.",
        )
    except Exception as exc:
        logger.exception(
            "[POST /api/recommend/doctor] Unexpected error: %s", exc
        )
        return APIResponse.internal_error(
            "Doctor referral service failed. Please try again."
        )


# ---------------------------------------------------------------------------
# GET /api/recommend/diseases
# ---------------------------------------------------------------------------

@recommendation_bp.route("/diseases", methods=["GET"])
def list_diseases():
    """
    List Known Diseases
    ---
    tags:
      - Recommendation
    summary: Return all disease names available in the recommendation services.
    description: |
        Aggregates disease names from:
        - symptom_Description.csv  (medicine service)
        - symptom_precaution.csv   (medicine service)
        - severity mapping         (severity service)
        - specialist mapping       (doctor service)

        Useful for auto-complete, validation, and frontend drop-downs.
    responses:
      200:
        description: Sorted list of known disease names.
      500:
        description: Internal service error.
    """
    logger.info("[GET /api/recommend/diseases] Fetching disease lists.")

    try:
        med_diseases      = set(_medicine_svc().list_known_diseases())
        severity_diseases = set(_severity_svc().get_all_diseases().keys())
        doctor_diseases   = set(_doctor_svc().get_specialist_list().keys())

        all_diseases = sorted(
            med_diseases | severity_diseases | doctor_diseases
        )

        return APIResponse.success(
            data={
                "total":    len(all_diseases),
                "diseases": all_diseases,
                "sources": {
                    "medicine_service": sorted(med_diseases),
                    "severity_service": sorted(severity_diseases),
                    "doctor_service":   sorted(doctor_diseases),
                },
            },
            message=f"{len(all_diseases)} diseases found across all recommendation services.",
        )

    except Exception as exc:
        logger.exception(
            "[GET /api/recommend/diseases] Unexpected error: %s", exc
        )
        return APIResponse.internal_error(
            "Failed to retrieve disease list. Please try again."
        )


# ---------------------------------------------------------------------------
# GET /api/recommend/health
# ---------------------------------------------------------------------------

@recommendation_bp.route("/health", methods=["GET"])
def recommendation_health():
    """
    Recommendation Service Health Check
    ---
    tags:
      - Recommendation
    summary: Verify all recommendation services are importable.
    responses:
      200:
        description: All recommendation services are healthy.
      503:
        description: One or more services failed to import.
    """
    try:
        from services.severity_service import SeverityService  # noqa: F401
        from services.medicine_service import MedicineService  # noqa: F401
        from services.doctor_service   import DoctorService    # noqa: F401

        return APIResponse.success(
            data={
                "severity_service": "healthy",
                "medicine_service": "healthy",
                "doctor_service":   "healthy",
            },
            message="All recommendation services are healthy.",
        )
    except Exception as exc:
        logger.exception(
            "[GET /api/recommend/health] Health check failed: %s", exc
        )
        return APIResponse.error(
            message=f"Recommendation service health check failed: {exc}",
            status_code=503,
        )
