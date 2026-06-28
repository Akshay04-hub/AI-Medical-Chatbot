"""
services/severity_service.py — Disease Severity Classification Service
=======================================================================
Module 4 | Medical Prediction API + Recommendation Engine

Responsibility:
    Classify a predicted disease as either MINOR or SEVERE based on a
    configurable internal dictionary.  This drives the downstream
    recommendation logic — MINOR diseases receive self-care guidance
    while SEVERE diseases trigger an urgent specialist referral.

Design notes:
    - The severity map is defined as a plain Python dict so it can be
      overridden in tests, extended via config, or replaced with a DB
      query in a future phase without changing the service interface.
    - `classify()` always returns a SeverityResult dataclass so callers
      can pattern-match cleanly.
    - Disease name matching is case-insensitive and whitespace-normalised.

Usage:
    from services.severity_service import SeverityService, Severity

    svc = SeverityService()
    result = svc.classify("Heart Attack")
    print(result.level)          # "SEVERE"
    print(result.is_severe)      # True
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Severity Level Enum
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    """Enumerated severity levels for predicted diseases."""
    MINOR  = "MINOR"
    SEVERE = "SEVERE"


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeverityResult:
    """
    Immutable result object returned by SeverityService.classify().

    Attributes
    ----------
    level       : Severity   — MINOR or SEVERE enum member
    is_severe   : bool       — Convenience flag; True when level == SEVERE
    disease     : str        — Normalised disease name that was classified
    source      : str        — "mapping" if found in dict, else "default"
    """
    level:     Severity
    is_severe: bool
    disease:   str
    source:    str


# ---------------------------------------------------------------------------
# Severity Service
# ---------------------------------------------------------------------------

class SeverityService:
    """
    Classifies a disease name as MINOR or SEVERE.

    Parameters
    ----------
    extra_minor  : dict[str, None] | None
        Optional additional minor-disease names to merge at runtime.
    extra_severe : dict[str, None] | None
        Optional additional severe-disease names to merge at runtime.
    """

    # ------------------------------------------------------------------
    # Built-in Disease Classification Dictionary
    # ------------------------------------------------------------------
    # Keys are lowercase, whitespace-normalised disease names.
    # Extend this dict without modifying any other module.
    # ------------------------------------------------------------------

    _MINOR_DISEASES: Dict[str, str] = {
        # Skin & Superficial
        "acne":                          "MINOR",
        "fungal infection":              "MINOR",
        "drug reaction":                 "MINOR",
        "allergy":                       "MINOR",
        "impetigo":                      "MINOR",
        "psoriasis":                     "MINOR",
        "varicose veins":                "MINOR",
        "chicken pox":                   "MINOR",

        # Respiratory (self-limiting)
        "common cold":                   "MINOR",
        "bronchial asthma":              "MINOR",

        # Digestive
        "gerd":                          "MINOR",
        "peptic ulcer diseae":           "MINOR",
        "peptic ulcer disease":          "MINOR",
        "gastroenteritis":               "MINOR",
        "chronic cholestasis":           "MINOR",
        "dimorphic hemmorhoids(piles)":  "MINOR",
        "dimorphic hemorrhoids(piles)":  "MINOR",

        # Musculoskeletal
        "arthritis":                     "MINOR",
        "osteoarthristis":               "MINOR",
        "osteoarthritis":                "MINOR",
        "cervical spondylosis":          "MINOR",

        # Neurological (non-critical)
        "(vertigo) paroymsal  positional vertigo": "MINOR",
        "(vertigo) paroxysmal positional vertigo":  "MINOR",
        "migraine":                      "MINOR",

        # Endocrine
        "hypothyroidism":                "MINOR",
        "hyperthyroidism":               "MINOR",
        "hypoglycemia":                  "MINOR",
        "diabetes":                      "MINOR",

        # Cardiovascular (non-acute)
        "hypertension":                  "MINOR",

        # Urinary
        "urinary tract infection":       "MINOR",
    }

    _SEVERE_DISEASES: Dict[str, str] = {
        # Cardiac
        "heart attack":                  "SEVERE",

        # Infectious / Parasitic
        "malaria":                       "SEVERE",
        "dengue":                        "SEVERE",
        "typhoid":                       "SEVERE",
        "tuberculosis":                  "SEVERE",
        "chicken pox":                   "SEVERE",   # overridden below if needed

        # Liver
        "jaundice":                      "SEVERE",
        "hepatitis a":                   "SEVERE",
        "hepatitis b":                   "SEVERE",
        "hepatitis c":                   "SEVERE",
        "hepatitis d":                   "SEVERE",
        "hepatitis e":                   "SEVERE",
        "alcoholic hepatitis":           "SEVERE",

        # Respiratory
        "pneumonia":                     "SEVERE",

        # Immune / Retroviral
        "aids":                          "SEVERE",

        # Neurological (critical)
        "paralysis (brain hemorrhage)":  "SEVERE",
    }

    def __init__(
        self,
        extra_minor:  Optional[Dict[str, str]] = None,
        extra_severe: Optional[Dict[str, str]] = None,
    ) -> None:
        # Build the master lookup: severe entries overwrite minor for same key.
        self._map: Dict[str, Severity] = {}

        for disease in self._MINOR_DISEASES:
            self._map[disease] = Severity.MINOR

        for disease in self._SEVERE_DISEASES:
            self._map[disease] = Severity.SEVERE   # severe wins if duplicate

        if extra_minor:
            for disease in extra_minor:
                self._map[self._normalise(disease)] = Severity.MINOR

        if extra_severe:
            for disease in extra_severe:
                self._map[self._normalise(disease)] = Severity.SEVERE

        logger.debug(
            "[SeverityService] Initialised with %d disease entries "
            "(%d minor, %d severe).",
            len(self._map),
            sum(1 for v in self._map.values() if v == Severity.MINOR),
            sum(1 for v in self._map.values() if v == Severity.SEVERE),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, disease: str) -> SeverityResult:
        """
        Classify a disease name as MINOR or SEVERE.

        Parameters
        ----------
        disease : str
            The disease name returned by the ML model
            (e.g. "Heart Attack", "Common Cold").

        Returns
        -------
        SeverityResult
            Immutable result with `.level`, `.is_severe`, `.disease`, `.source`.

        Notes
        -----
        - Matching is case-insensitive and strips extra whitespace.
        - Unknown diseases default to MINOR to avoid false alarms.
          A WARNING is logged so the mapping can be updated.
        """
        if not disease or not isinstance(disease, str):
            logger.warning(
                "[SeverityService] classify() received empty/invalid disease: %r",
                disease,
            )
            return SeverityResult(
                level=Severity.MINOR,
                is_severe=False,
                disease=str(disease),
                source="default",
            )

        norm = self._normalise(disease)
        level = self._map.get(norm)

        if level is None:
            logger.warning(
                "[SeverityService] Disease '%s' (normalised: '%s') not found "
                "in severity map — defaulting to MINOR. "
                "Consider adding it to the mapping.",
                disease,
                norm,
            )
            level  = Severity.MINOR
            source = "default"
        else:
            source = "mapping"

        logger.info(
            "[SeverityService] '%s' → %s (source=%s)", disease, level.value, source
        )

        return SeverityResult(
            level=level,
            is_severe=(level == Severity.SEVERE),
            disease=disease,
            source=source,
        )

    def get_all_diseases(self) -> Dict[str, str]:
        """
        Return the complete disease → severity mapping as a plain dict.

        Returns
        -------
        dict[str, str]
            Keys are normalised disease names; values are "MINOR" or "SEVERE".
        """
        return {k: v.value for k, v in self._map.items()}

    def add_disease(self, disease: str, severity: Severity) -> None:
        """
        Dynamically add or override a single disease entry.

        Parameters
        ----------
        disease  : str      — Disease name (will be normalised).
        severity : Severity — MINOR or SEVERE.
        """
        norm = self._normalise(disease)
        self._map[norm] = severity
        logger.info(
            "[SeverityService] Added/updated: '%s' → %s", norm, severity.value
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(disease: str) -> str:
        """Lowercase + strip whitespace for case-insensitive dict lookup."""
        return " ".join(disease.strip().lower().split())
