"""
services/doctor_service.py — Specialist Doctor Referral Service
================================================================
Module 4 | Medical Prediction API + Recommendation Engine

Responsibility:
    For SEVERE diseases, return the appropriate medical specialist
    and an urgency-level recommendation message so the patient can
    seek timely expert care.

Design notes:
    - The disease-to-specialist mapping is maintained as an internal dict
      keyed by lowercase, whitespace-normalised disease names.
    - The mapping is configurable at instantiation time via `extra_mappings`
      so it can be extended without touching this file.
    - Unknown SEVERE diseases default to "General Physician" with a
      "Consult immediately" message and a WARNING is logged.
    - `DoctorReferral` is a frozen dataclass — immutable and safely
      hashable / serialisable.

Usage:
    from services.doctor_service import DoctorService

    svc = DoctorService()
    referral = svc.get_referral("Heart Attack")
    print(referral.specialist)      # "Cardiologist"
    print(referral.recommendation)  # "Consult immediately."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoctorReferral:
    """
    Immutable specialist referral returned by DoctorService.

    Attributes
    ----------
    disease        : str  — Disease name that triggered this referral.
    specialist     : str  — Medical specialist to consult.
    recommendation : str  — Urgency / action message for the patient.
    found          : bool — True if disease was in the mapping dict.
    """
    disease:        str
    specialist:     str
    recommendation: str
    found:          bool


# ---------------------------------------------------------------------------
# Doctor Service
# ---------------------------------------------------------------------------

class DoctorService:
    """
    Maps SEVERE diseases to the appropriate medical specialist and
    generates a referral recommendation.

    Parameters
    ----------
    extra_mappings : dict[str, dict] | None
        Additional disease → specialist mappings to merge at runtime.
        Each value must be a dict with keys ``specialist`` and
        optionally ``recommendation``.

    Example::

        svc = DoctorService(extra_mappings={
            "Ebola": {
                "specialist":     "Infectious Disease Specialist",
                "recommendation": "Isolate and consult immediately.",
            }
        })
    """

    # ------------------------------------------------------------------
    # Built-in Disease → Specialist Mapping
    # ------------------------------------------------------------------
    # Keys must be lowercase, whitespace-normalised.
    # "recommendation" defaults to the class-level default if omitted.
    # ------------------------------------------------------------------

    _DEFAULT_RECOMMENDATION = "Consult immediately."

    _MAPPING: Dict[str, Dict[str, str]] = {

        # ── Cardiac ──────────────────────────────────────────────────
        "heart attack": {
            "specialist":     "Cardiologist",
            "recommendation": "Call emergency services immediately. "
                              "Chew an aspirin if available and consult immediately.",
        },

        # ── Infectious / Parasitic ────────────────────────────────────
        "malaria": {
            "specialist":     "General Physician",
            "recommendation": "Consult immediately. "
                              "Prompt anti-malarial therapy is critical.",
        },
        "dengue": {
            "specialist":     "General Physician",
            "recommendation": "Consult immediately. "
                              "Monitor platelet count and stay hydrated.",
        },
        "typhoid": {
            "specialist":     "General Physician",
            "recommendation": "Consult immediately. "
                              "Antibiotic therapy must be initiated promptly.",
        },
        "tuberculosis": {
            "specialist":     "Pulmonologist",
            "recommendation": "Consult immediately. "
                              "TB requires supervised multi-drug treatment.",
        },
        "chicken pox": {
            "specialist":     "Dermatologist",
            "recommendation": "Consult a dermatologist. "
                              "Isolate to prevent spreading to others.",
        },

        # ── Liver ─────────────────────────────────────────────────────
        "jaundice": {
            "specialist":     "Gastroenterologist",
            "recommendation": "Consult immediately. "
                              "Liver function tests are required urgently.",
        },
        "hepatitis a": {
            "specialist":     "Gastroenterologist",
            "recommendation": "Consult immediately. "
                              "Rest, hydration, and close monitoring required.",
        },
        "hepatitis b": {
            "specialist":     "Hepatologist",
            "recommendation": "Consult immediately. "
                              "Antiviral therapy assessment is needed.",
        },
        "hepatitis c": {
            "specialist":     "Hepatologist",
            "recommendation": "Consult immediately. "
                              "Direct-acting antiviral (DAA) therapy evaluation needed.",
        },
        "hepatitis d": {
            "specialist":     "Hepatologist",
            "recommendation": "Consult immediately. "
                              "Co-infection with Hepatitis B requires urgent management.",
        },
        "hepatitis e": {
            "specialist":     "Gastroenterologist",
            "recommendation": "Consult immediately. "
                              "Monitor liver function; avoid alcohol completely.",
        },
        "alcoholic hepatitis": {
            "specialist":     "Gastroenterologist",
            "recommendation": "Consult immediately. "
                              "Complete cessation of alcohol is mandatory.",
        },

        # ── Respiratory ───────────────────────────────────────────────
        "pneumonia": {
            "specialist":     "Pulmonologist",
            "recommendation": "Consult immediately. "
                              "Antibiotic or antiviral therapy may be required.",
        },

        # ── Immune / Retroviral ───────────────────────────────────────
        "aids": {
            "specialist":     "Infectious Disease Specialist",
            "recommendation": "Consult immediately. "
                              "Antiretroviral therapy (ART) management is essential.",
        },

        # ── Neurological (critical) ───────────────────────────────────
        "paralysis (brain hemorrhage)": {
            "specialist":     "Neurologist",
            "recommendation": "Call emergency services immediately. "
                              "Urgent neurosurgical evaluation may be required.",
        },

        # ── Skin Diseases ─────────────────────────────────────────────
        "acne": {
            "specialist":     "Dermatologist",
            "recommendation": "Consult a dermatologist.",
        },
        "fungal infection": {
            "specialist":     "Dermatologist",
            "recommendation": "Consult a dermatologist.",
        },
        "drug reaction": {
            "specialist":     "Dermatologist",
            "recommendation": "Consult a dermatologist.",
        },
        "psoriasis": {
            "specialist":     "Dermatologist",
            "recommendation": "Consult a dermatologist.",
        },
        "impetigo": {
            "specialist":     "Dermatologist",
            "recommendation": "Consult a dermatologist.",
        },

        # ── Endocrine ─────────────────────────────────────────────────
        "diabetes": {
            "specialist":     "Endocrinologist",
            "recommendation": "Consult an endocrinologist.",
        },

        # ── Cardiovascular (Hypertension) ─────────────────────────────
        "hypertension": {
            "specialist":     "Cardiologist",
            "recommendation": "Consult a cardiologist.",
        },

        # ── Neurological (Migraine) ───────────────────────────────────
        "migraine": {
            "specialist":     "Neurologist",
            "recommendation": "Consult a neurologist.",
        },

        # ── Respiratory (Asthma) ──────────────────────────────────────
        "asthma": {
            "specialist":     "Pulmonologist",
            "recommendation": "Consult a pulmonologist.",
        },
        "bronchial asthma": {
            "specialist":     "Pulmonologist",
            "recommendation": "Consult a pulmonologist.",
        },
    }

    def __init__(
        self,
        extra_mappings: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        # Build a mutable working copy of the built-in mapping
        self._map: Dict[str, Dict[str, str]] = {
            k: dict(v) for k, v in self._MAPPING.items()
        }

        if extra_mappings:
            for disease, info in extra_mappings.items():
                norm = self._normalise(disease)
                self._map[norm] = info
                logger.debug("[DoctorService] Extra mapping added: '%s'", norm)

        logger.debug(
            "[DoctorService] Initialised with %d disease-to-specialist entries.",
            len(self._map),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_referral(self, disease: str) -> DoctorReferral:
        """
        Return the specialist referral for a given SEVERE disease.

        Parameters
        ----------
        disease : str
            Disease name from the ML model (e.g. "Heart Attack").

        Returns
        -------
        DoctorReferral
            Frozen dataclass with ``specialist`` and ``recommendation``.
            Falls back to "General Physician" / "Consult immediately."
            if the disease is not in the mapping, and logs a WARNING.
        """
        if not disease or not isinstance(disease, str):
            logger.warning(
                "[DoctorService] get_referral() received invalid disease: %r", disease
            )
            return DoctorReferral(
                disease=str(disease),
                specialist="General Physician",
                recommendation=self._DEFAULT_RECOMMENDATION,
                found=False,
            )

        norm  = self._normalise(disease)
        entry = self._map.get(norm)

        if entry is None:
            logger.warning(
                "[DoctorService] Disease '%s' (normalised: '%s') not found "
                "in specialist mapping — defaulting to General Physician. "
                "Consider adding it to the mapping.",
                disease,
                norm,
            )
            return DoctorReferral(
                disease=disease,
                specialist="General Physician",
                recommendation=self._DEFAULT_RECOMMENDATION,
                found=False,
            )

        specialist     = entry.get("specialist", "General Physician")
        recommendation = "Consult immediately."

        logger.info(
            "[DoctorService] '%s' → %s | %s", disease, specialist, recommendation
        )

        return DoctorReferral(
            disease=disease,
            specialist=specialist,
            recommendation=recommendation,
            found=True,
        )

    def get_specialist_list(self) -> Dict[str, str]:
        """
        Return a mapping of all known diseases to their specialist.

        Returns
        -------
        dict[str, str]
            Keys are normalised disease names; values are specialist names.
        """
        return {k: v.get("specialist", "General Physician") for k, v in self._map.items()}

    def add_mapping(
        self,
        disease:        str,
        specialist:     str,
        recommendation: str = "",
    ) -> None:
        """
        Dynamically add or override a disease-to-specialist mapping.

        Parameters
        ----------
        disease        : str  — Disease name (will be normalised).
        specialist     : str  — Medical specialist.
        recommendation : str  — Optional urgency message.
        """
        norm = self._normalise(disease)
        self._map[norm] = {
            "specialist":     specialist,
            "recommendation": recommendation or self._DEFAULT_RECOMMENDATION,
        }
        logger.info(
            "[DoctorService] Added/updated: '%s' → %s", norm, specialist
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(disease: str) -> str:
        """Lowercase + collapse whitespace for case-insensitive dict lookup."""
        return " ".join(disease.strip().lower().split())
