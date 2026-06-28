"""
api/prediction_routes.py — Disease Prediction API Endpoint
===========================================================
Module 4 | Medical Prediction API + Recommendation Engine

Endpoint:
    POST /api/predict

Flow:
    1.  Validate JSON body  →  extract "text" field
    2.  SymptomExtractor    →  BioBERT NLP pipeline  →  symptom list
    3.  DiseasePredictor    →  ML model (best_model.joblib)  →  prediction
    4.  Confidence gate     →  LOW_CONFIDENCE  →  return early
    5.  SeverityService     →  MINOR or SEVERE classification
    6.  If MINOR: MedicineService  →  description + precautions + disclaimer
    7.  If SEVERE: DoctorService   →  specialist + recommendation
    8.  Return structured JSON

Swagger-compatible docstrings are included on every route so that
flask-restx / flasgger can auto-generate the API specification.

Blueprint:
    Name        : prediction_bp
    URL prefix  : /api/predict   (registered in api/__init__.py)

Usage (programmatic):
    from api.prediction_routes import prediction_bp
    app.register_blueprint(prediction_bp, url_prefix="/api/predict")

Example request:
    POST /api/predict
    Content-Type: application/json

    { "text": "I have fever and headache." }

Example responses — see route docstrings below.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any, Dict

from flask import Blueprint, request, jsonify

from utils.response_helper import APIResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------
prediction_bp = Blueprint("prediction", __name__)


# ---------------------------------------------------------------------------
# Lazy-loaded singleton accessors
# ---------------------------------------------------------------------------
# We use @lru_cache(maxsize=1) to create a process-level singleton for each
# heavy resource (SymptomExtractor + services).  This ensures the BioBERT
# model and CSV data are loaded exactly once per worker process.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_extractor():
    """
    Return the singleton SymptomExtractor instance.
    Loads BioBERT + ML model on first call — subsequent calls are O(1).
    """
    from nlp.symptom_extractor import SymptomExtractor
    logger.info("[PredictionRoute] Initialising SymptomExtractor (first call)…")
    extractor = SymptomExtractor(use_biobert=True, top_n_diseases=5)
    extractor._init()   # trigger lazy load now, not on first request
    return extractor


@lru_cache(maxsize=1)
def _get_severity_service():
    """Return the singleton SeverityService instance."""
    from services.severity_service import SeverityService
    return SeverityService()


@lru_cache(maxsize=1)
def _get_medicine_service():
    """Return the singleton MedicineService instance."""
    from services.medicine_service import MedicineService
    return MedicineService()


@lru_cache(maxsize=1)
def _get_doctor_service():
    """Return the singleton DoctorService instance."""
    from services.doctor_service import DoctorService
    return DoctorService()


# ---------------------------------------------------------------------------
# POST /api/predict
# ---------------------------------------------------------------------------

@prediction_bp.route("/", methods=["POST"])
def predict():
    """
    Disease Prediction Endpoint
    ---
    tags:
      - Prediction
    summary: Predict disease from free-text symptom description.
    description: |
        Accepts a natural-language description of symptoms, extracts
        symptoms using the BioBERT NLP pipeline, runs the trained
        RandomForest ML model, applies the 80% confidence gate, and
        returns either a LOW_CONFIDENCE prompt or a full prediction
        with severity-specific recommendations.

        **Flow:**
        ```
        User Text → BioBERT → Symptoms → ML Model → Confidence Check
                        ↓                                ↓
                  LOW_CONFIDENCE              ≥ 80 % confidence
                  (ask for more)          → Severity → MINOR | SEVERE
                                              ↓           ↓
                                         Medicine     Doctor Referral
        ```

        **LOW_CONFIDENCE response (confidence < 80 %):**
        ```json
        {
          "status":  "LOW_CONFIDENCE",
          "message": "Please provide more symptoms."
        }
        ```

        **SUCCESS – MINOR disease:**
        ```json
        {
          "status":       "SUCCESS",
          "disease":      "Common Cold",
          "confidence":   95.0,
          "severity":     "MINOR",
          "description":  "A viral infection of the upper respiratory tract.",
          "precautions":  ["drink vitamin c rich drinks", "take vapour"],
          "medicine":     "Consult physician before taking medicines."
        }
        ```

        **SUCCESS – SEVERE disease:**
        ```json
        {
          "status":         "SUCCESS",
          "disease":        "Heart Attack",
          "confidence":     92.0,
          "severity":       "SEVERE",
          "specialist":     "Cardiologist",
          "recommendation": "Call emergency services immediately."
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
          required:
            - text
          properties:
            text:
              type: string
              example: "I have fever and headache."
    responses:
      200:
        description: Prediction result (SUCCESS or LOW_CONFIDENCE)
      400:
        description: Missing or invalid request body
      422:
        description: No symptoms recognised in the provided text
      500:
        description: Internal prediction pipeline error
    """
    t0 = time.perf_counter()
    logger.info("[POST /api/predict] Request received.")

    # ── 1. Validate request body ─────────────────────────────────────────
    if not request.is_json:
        logger.warning("[POST /api/predict] Non-JSON Content-Type.")
        return APIResponse.bad_request(
            "Request must be JSON. Set Content-Type: application/json."
        )

    body = request.get_json(silent=True)
    if not body or not isinstance(body, dict):
        logger.warning("[POST /api/predict] Empty or malformed JSON body.")
        return APIResponse.bad_request("Request body must be a non-empty JSON object.")

    text = body.get("text", "")
    if not isinstance(text, str) or not text.strip():
        logger.warning("[POST /api/predict] 'text' field missing or empty.")
        return APIResponse.bad_request(
            "Field 'text' is required and must be a non-empty string. "
            "Example: {\"text\": \"I have fever and headache.\"}"
        )

    logger.info("[POST /api/predict] Input text: %r", text[:120])

    # ── 2. Run BioBERT + ML prediction pipeline ──────────────────────────
    try:
        extractor  = _get_extractor()
        nlp_result = extractor.extract_and_predict(text.strip())
    except Exception as exc:
        logger.exception("[POST /api/predict] Prediction pipeline crashed: %s", exc)
        return APIResponse.internal_error(
            "The prediction service is temporarily unavailable. "
            "Please try again later."
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    # ── 3. Handle pipeline-level errors (no symptoms extracted) ──────────
    if nlp_result.get("error"):
        logger.warning(
            "[POST /api/predict] Pipeline error: %s", nlp_result["error"]
        )
        return APIResponse.error(
            message=nlp_result["error"],
            status_code=422,
        )

    # ── 4. Confidence gate (LOW_CONFIDENCE — already decided by pipeline) ─
    if nlp_result.get("status") == "LOW_CONFIDENCE":
        logger.info(
            "[POST /api/predict] LOW_CONFIDENCE: %.2f%%. Returning early.",
            nlp_result.get("confidence", 0.0),
        )
        response_payload = {
            "status":               "LOW_CONFIDENCE",
            "message":              "Please provide more symptoms.",
            "recognized_symptoms":  nlp_result.get("recognized_symptoms", []),
            "confidence":           nlp_result.get("confidence"),
        }
        return jsonify(response_payload), 200

    # ── 5. Extract top disease & confidence ──────────────────────────────
    disease    = nlp_result.get("disease", "")
    confidence = nlp_result.get("confidence", 0.0)
    symptoms   = nlp_result.get("symptoms", [])

    if not disease:
        logger.error(
            "[POST /api/predict] Pipeline returned HIGH_CONFIDENCE "
            "but disease is empty. Raw result: %s", nlp_result
        )
        return APIResponse.internal_error(
            "Prediction returned an unexpected result. Please try again."
        )

    logger.info(
        "[POST /api/predict] Prediction: disease='%s', confidence=%.2f%%",
        disease, confidence,
    )

    # ── 6. Severity classification ────────────────────────────────────────
    try:
        severity_svc    = _get_severity_service()
        severity_result = severity_svc.classify(disease)
    except Exception as exc:
        logger.exception(
            "[POST /api/predict] SeverityService failed: %s", exc
        )
        return APIResponse.internal_error(
            "Severity classification failed. Please try again."
        )

    # ── 7a. MINOR disease → medicine + precautions ────────────────────────
    if not severity_result.is_severe:
        try:
            med_svc      = _get_medicine_service()
            disease_info = med_svc.get_disease_info(disease)
        except Exception as exc:
            logger.exception(
                "[POST /api/predict] MedicineService failed: %s", exc
            )
            disease_info = None  # degrade gracefully

        response_payload = {
            "status":       "SUCCESS",
            "disease":      disease,
            "confidence":   confidence,
            "severity":     severity_result.level.value,
            "description":  disease_info.description if disease_info else "",
            "precautions":  disease_info.precautions if disease_info else [],
            "medicine":     disease_info.medicine    if disease_info else
                            "Consult physician before taking medicines.",
        }

        logger.info(
            "[POST /api/predict] MINOR SUCCESS — '%s' | %.2f%% | %dms",
            disease, confidence, elapsed_ms,
        )
        return jsonify(response_payload), 200

    # ── 7b. SEVERE disease → specialist referral ──────────────────────────
    try:
        doc_svc  = _get_doctor_service()
        referral = doc_svc.get_referral(disease)
    except Exception as exc:
        logger.exception(
            "[POST /api/predict] DoctorService failed: %s", exc
        )
        referral = None  # degrade gracefully

    response_payload = {
        "status":         "SUCCESS",
        "disease":        disease,
        "confidence":     confidence,
        "severity":       severity_result.level.value,
        "specialist":     referral.specialist     if referral else "General Physician",
        "recommendation": referral.recommendation if referral else "Consult immediately.",
    }

    logger.info(
        "[POST /api/predict] SEVERE SUCCESS — '%s' | %.2f%% | specialist='%s' | %dms",
        disease, confidence,
        response_payload["specialist"],
        elapsed_ms,
    )
    return jsonify(response_payload), 200


# ---------------------------------------------------------------------------
# GET /api/predict/health  — lightweight liveness probe for this blueprint
# ---------------------------------------------------------------------------

@prediction_bp.route("/health", methods=["GET"])
def prediction_health():
    """
    Prediction Service Health Check
    ---
    tags:
      - Prediction
    summary: Check if the prediction pipeline is ready.
    description: |
        Verifies that the ML model artefact exists and the supporting
        services (severity, medicine, doctor) are importable.
        Does NOT trigger model loading — returns a lightweight status.
    responses:
      200:
        description: Prediction service is available.
      503:
        description: Prediction service is not ready.
    """
    try:
        import os
        model_path = os.path.normpath(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "models", "best_model.joblib",
            )
        )
        model_exists = os.path.isfile(model_path)

        # Quick import checks (no heavy loading)
        from nlp.symptom_extractor import SymptomExtractor   # noqa: F401
        from services.severity_service import SeverityService  # noqa: F401
        from services.medicine_service import MedicineService  # noqa: F401
        from services.doctor_service   import DoctorService    # noqa: F401

        return APIResponse.success(
            data={
                "prediction_service": "ready" if model_exists else "model_missing",
                "model_file_exists":  model_exists,
                "services": {
                    "severity_service": "importable",
                    "medicine_service": "importable",
                    "doctor_service":   "importable",
                },
            },
            message="Prediction service health check passed.",
        )

    except Exception as exc:
        logger.exception("[GET /api/predict/health] Health check failed: %s", exc)
        return APIResponse.error(
            message=f"Prediction service health check failed: {exc}",
            status_code=503,
        )
