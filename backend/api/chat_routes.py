"""
api/chat_routes.py — Conversational Symptom Collection Endpoint
===============================================================
Blueprint: chat_bp
URL prefix: /api/predict/chat  (registered in api/__init__.py)

Endpoint
--------
    POST /api/predict/chat

This is the ONLY new endpoint added for the conversational flow.
It does NOT modify the existing POST /api/predict/ endpoint.

Flow per request
----------------
1.  Validate JSON body → extract "text" and "session_id".
2.  Retrieve (or create) the in-memory session via ConversationManager.
3.  Run BioBERT NLP pipeline to extract symptoms from the new user text.
4.  Merge newly extracted symptoms with previously accumulated ones.
5.  Increment round counter.
6.  Run DiseasePredictor on the FULL accumulated symptom list.
7a. HIGH_CONFIDENCE (≥80%) → run severity/medicine/doctor services → SUCCESS.
7b. LOW_CONFIDENCE + rounds < MAX_ROUNDS → ask for more symptoms.
7c. LOW_CONFIDENCE + rounds ≥ MAX_ROUNDS → MAX_ROUNDS_REACHED.
8.  On SUCCESS or MAX_ROUNDS_REACHED, close the session.

Response shapes
---------------
NEEDS_MORE:
    {
      "status":               "NEEDS_MORE",
      "session_id":           str,
      "round":                int,
      "recognized_symptoms":  list[str],   ← from this turn only
      "accumulated_symptoms": list[str],   ← all rounds combined
      "suggested_symptoms":   list[str],   ← follow-up hints
      "message":              str
    }

SUCCESS:
    {
      "status":               "SUCCESS",
      "session_id":           str,
      "disease":              str,
      "confidence":           float,
      "severity":             str,
      "description":          str,          (MINOR)
      "precautions":          list[str],    (MINOR)
      "medicine":             str,          (MINOR)
      "specialist":           str,          (SEVERE)
      "recommendation":       str,          (SEVERE)
      "accumulated_symptoms": list[str]
    }

MAX_ROUNDS_REACHED:
    {
      "status":  "MAX_ROUNDS_REACHED",
      "message": "I'm still not confident enough..."
    }

NO_SYMPTOMS:
    {
      "status":  "NO_SYMPTOMS",
      "message": str
    }

ERROR / 400 / 422 / 500 — standard APIResponse envelopes.
"""

from __future__ import annotations

import logging
import time
import uuid
from functools import lru_cache
from typing import Any, Dict, List, Optional

from flask import Blueprint, request, jsonify

from utils.response_helper import APIResponse
from chatbot.conversation_manager import get_conversation_manager, MAX_ROUNDS
from chatbot.symptom_suggester import suggest_symptoms

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------
chat_bp = Blueprint("chat", __name__)


# ---------------------------------------------------------------------------
# Lazy-loaded singleton accessors (reuse the same instances as prediction_routes)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_extractor():
    """Return the singleton SymptomExtractor (shared with prediction_routes)."""
    from nlp.symptom_extractor import SymptomExtractor
    logger.info("[ChatRoute] Initialising SymptomExtractor (first call)…")
    extractor = SymptomExtractor(use_biobert=True, top_n_diseases=5)
    extractor._init()
    return extractor


@lru_cache(maxsize=1)
def _get_predictor():
    """Return the singleton DiseasePredictor."""
    from ml.predict import DiseasePredictor
    predictor = DiseasePredictor(top_n=5)
    predictor._ensure_loaded()
    return predictor


@lru_cache(maxsize=1)
def _get_severity_service():
    from services.severity_service import SeverityService
    return SeverityService()


@lru_cache(maxsize=1)
def _get_medicine_service():
    from services.medicine_service import MedicineService
    return MedicineService()


@lru_cache(maxsize=1)
def _get_doctor_service():
    from services.doctor_service import DoctorService
    return DoctorService()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_symptom(sym: str) -> str:
    """Convert underscore_form to human-readable 'title case' for display."""
    return sym.replace("_", " ").strip().title()


def _build_needs_more_message(
    round_num: int,
    recognized: List[str],
    accumulated: List[str],
    suggestions: List[str],
) -> str:
    """
    Build a conversational, doctor-like message for the NEEDS_MORE response.
    No LLM — purely template-based.
    """
    # Rounds 1, 2 → specific wording; 3+ → generic but still welcoming
    if round_num == 1:
        if recognized:
            sym_list = "\n".join(f"  • {_format_symptom(s)}" for s in recognized)
            intro = (
                f"I recognized the following symptom(s):\n{sym_list}\n\n"
                "I need a few more details to make an accurate prediction."
            )
        else:
            intro = "I need a few more details to make an accurate prediction."
    elif round_num == 2:
        all_str = ", ".join(_format_symptom(s) for s in accumulated)
        intro = (
            f"Almost there. So far I have: {all_str}.\n\n"
            "Can you also tell me if you have any of the following?"
        )
    else:
        # Rounds 3+ — keep collecting, ML confidence check always runs first
        all_str = ", ".join(_format_symptom(s) for s in accumulated)
        intro = (
            f"Thank you — I now have: {all_str}.\n\n"
            "I still need a bit more information to be confident in my diagnosis. "
            "Please describe any additional symptoms you may be experiencing."
        )

    if suggestions:
        sug_list = "\n".join(f"  • {_format_symptom(s)}" for s in suggestions)
        body = f"Do you also have any of these?\n{sug_list}"
    else:
        body = "Please describe any other symptoms you are experiencing."

    footer = "\nTell me whichever symptoms apply to you."
    return f"{intro}\n\n{body}{footer}"


def _build_full_prediction_response(
    session_id: str,
    disease: str,
    confidence: float,
    accumulated: List[str],
) -> Dict[str, Any]:
    """
    Run severity + medicine/doctor services and build the final SUCCESS payload.
    This mirrors the logic in prediction_routes.py exactly.
    """
    severity_svc    = _get_severity_service()
    severity_result = severity_svc.classify(disease)

    base = {
        "status":               "SUCCESS",
        "session_id":           session_id,
        "disease":              disease,
        "confidence":           confidence,
        "severity":             severity_result.level.value,
        "accumulated_symptoms": accumulated,
    }

    if not severity_result.is_severe:
        # MINOR — medicine + precautions
        try:
            med_svc      = _get_medicine_service()
            disease_info = med_svc.get_disease_info(disease)
            base["description"] = disease_info.description if disease_info else ""
            base["precautions"] = disease_info.precautions if disease_info else []
            base["medicine"]    = (
                disease_info.medicine if disease_info
                else "Consult physician before taking medicines."
            )
        except Exception as exc:
            logger.exception("[ChatRoute] MedicineService failed: %s", exc)
            base["description"] = ""
            base["precautions"] = []
            base["medicine"]    = "Consult physician before taking medicines."
    else:
        # SEVERE — specialist referral
        try:
            doc_svc  = _get_doctor_service()
            referral = doc_svc.get_referral(disease)
            base["specialist"]     = referral.specialist     if referral else "General Physician"
            base["recommendation"] = referral.recommendation if referral else "Consult immediately."
        except Exception as exc:
            logger.exception("[ChatRoute] DoctorService failed: %s", exc)
            base["specialist"]     = "General Physician"
            base["recommendation"] = "Consult immediately."

    return base


# ---------------------------------------------------------------------------
# POST /api/predict/chat
# ---------------------------------------------------------------------------

@chat_bp.route("/", methods=["POST"])
def chat_predict():
    """
    Conversational Disease Prediction Endpoint
    ---
    tags:
      - Chat
    summary: Multi-round conversational symptom collection and disease prediction.
    description: |
        Accepts a user message and an optional session_id.
        Extracts symptoms via BioBERT, accumulates them across rounds,
        and runs the RandomForest model on the growing symptom set.

        Returns NEEDS_MORE when confidence < 80% and rounds remain.
        Returns SUCCESS when confidence ≥ 80%.
        Returns MAX_ROUNDS_REACHED after 7 unsuccessful rounds.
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
              example: "I have fever and headache"
            session_id:
              type: string
              example: "550e8400-e29b-41d4-a716-446655440000"
    responses:
      200:
        description: NEEDS_MORE | SUCCESS | MAX_ROUNDS_REACHED | NO_SYMPTOMS
      400:
        description: Missing or invalid request body
      500:
        description: Internal pipeline error
    """
    t0 = time.perf_counter()
    logger.info("[POST /api/predict/chat] Request received.")

    # ── 1. Validate JSON body ────────────────────────────────────────────
    if not request.is_json:
        return APIResponse.bad_request(
            "Request must be JSON. Set Content-Type: application/json."
        )

    body = request.get_json(silent=True)
    if not body or not isinstance(body, dict):
        return APIResponse.bad_request("Request body must be a non-empty JSON object.")

    text = body.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return APIResponse.bad_request(
            "Field 'text' is required and must be a non-empty string."
        )

    # session_id is optional — generate one if not supplied
    session_id: str = body.get("session_id", "") or str(uuid.uuid4())
    logger.info(
        "[ChatRoute] session=%s | text=%r", session_id, text[:80]
    )

    # ── 2. Retrieve / create session ─────────────────────────────────────
    mgr = get_conversation_manager()
    mgr.get_or_create(session_id)   # touch / create

    # ── 3. Extract symptoms from this turn's text ────────────────────────
    try:
        extractor        = _get_extractor()
        this_turn_syms   = extractor.extract_symptoms(text.strip())
    except Exception as exc:
        logger.exception("[ChatRoute] SymptomExtractor failed: %s", exc)
        return APIResponse.internal_error(
            "The symptom extraction service is temporarily unavailable."
        )

    logger.info(
        "[ChatRoute] session=%s | extracted this turn: %s", session_id, this_turn_syms
    )

    # ── 4. Accumulate symptoms ────────────────────────────────────────────
    accumulated = mgr.add_symptoms(session_id, this_turn_syms)

    # ── 5. Handle the case where NO symptoms were found (this turn OR total)
    if not accumulated:
        # Don't increment round — user hasn't provided anything useful yet
        return jsonify({
            "status":     "NO_SYMPTOMS",
            "session_id": session_id,
            "message": (
                "I couldn't recognise any symptoms in what you described. "
                "Could you describe what you're feeling in more detail? "
                "For example: 'I have fever', 'I feel nauseous', 'I have chest pain'."
            ),
        }), 200

    # ── 6. Increment round (counts each valid reply from the user) ────────
    round_num = mgr.increment_round(session_id)
    logger.info(
        "[ChatRoute] session=%s | round=%d | accumulated=%s",
        session_id, round_num, accumulated,
    )

    # ── 7. Run ML prediction on the full accumulated symptom list ─────────
    try:
        predictor      = _get_predictor()
        pred_result    = predictor.predict(accumulated)
    except Exception as exc:
        logger.exception("[ChatRoute] DiseasePredictor failed: %s", exc)
        return APIResponse.internal_error(
            "The prediction model is temporarily unavailable."
        )

    predictions     = pred_result.get("predictions", [])
    low_confidence  = pred_result.get("low_confidence", True)
    top1_confidence = predictions[0]["confidence_pct"] if predictions else 0.0
    top1_disease    = predictions[0]["disease"]        if predictions else ""

    logger.info(
        "[ChatRoute] session=%s | top1='%s' | conf=%.2f%% | low=%s",
        session_id, top1_disease, top1_confidence, low_confidence,
    )

    # ── 7a. HIGH_CONFIDENCE → ML model says we have enough info ──────────
    #         This check runs EVERY round, regardless of round count.
    #         A confident prediction always ends the conversation immediately.
    if not low_confidence and top1_disease:
        mgr.close(session_id)
        payload = _build_full_prediction_response(
            session_id=session_id,
            disease=top1_disease,
            confidence=top1_confidence,
            accumulated=accumulated,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "[ChatRoute] SUCCESS — session=%s disease='%s' conf=%.2f%% round=%d %dms",
            session_id, top1_disease, top1_confidence, round_num, elapsed_ms,
        )
        return jsonify(payload), 200

    # ── 7b. LOW_CONFIDENCE + max rounds exhausted → inconclusive ──────────
    #         Only reached when ML confidence is STILL below 80% after all
    #         allowed rounds. The round limit is a last-resort fallback, not
    #         a primary termination condition.
    if mgr.is_max_rounds(session_id):
        mgr.close(session_id)
        logger.info(
            "[ChatRoute] MAX_ROUNDS_REACHED — session=%s round=%d accumulated=%s conf=%.2f%%",
            session_id, round_num, accumulated, top1_confidence,
        )
        return jsonify({
            "status":  "MAX_ROUNDS_REACHED",
            "session_id": session_id,
            "message": (
                "I'm still not confident enough to identify your condition based on the "
                "symptoms provided. This could be because the symptoms overlap several "
                "possible conditions.\n\n"
                "Please consult a qualified physician or visit a healthcare facility "
                "for a proper diagnosis."
            ),
        }), 200

    # ── 7c. LOW_CONFIDENCE + rounds remaining → ask for more symptoms ─────
    # Generate suggestions from the top disease candidates
    suggestions = suggest_symptoms(
        top_predictions=predictions,
        already_collected=accumulated,
        top_k=6,
    )

    message = _build_needs_more_message(
        round_num=round_num,
        recognized=this_turn_syms,
        accumulated=accumulated,
        suggestions=suggestions,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    logger.info(
        "[ChatRoute] NEEDS_MORE — session=%s round=%d suggestions=%s %dms",
        session_id, round_num, suggestions, elapsed_ms,
    )

    return jsonify({
        "status":               "NEEDS_MORE",
        "session_id":           session_id,
        "round":                round_num,
        "recognized_symptoms":  this_turn_syms,
        "accumulated_symptoms": accumulated,
        "suggested_symptoms":   suggestions,
        "message":              message,
    }), 200


# ---------------------------------------------------------------------------
# GET /api/predict/chat/session/<session_id> — debug / inspection endpoint
# ---------------------------------------------------------------------------

@chat_bp.route("/session/<session_id>", methods=["GET"])
def get_session_info(session_id: str):
    """
    Session Debug Endpoint
    ---
    tags:
      - Chat
    summary: Inspect the current state of a chat session.
    description: Useful for debugging or testing conversation memory.
    responses:
      200:
        description: Session found.
      404:
        description: Session not found.
    """
    mgr  = get_conversation_manager()
    info = mgr.session_info(session_id)
    if info is None:
        return APIResponse.not_found(f"Session '{session_id}' not found or has expired.")
    return APIResponse.success(data=info, message="Session retrieved.")
