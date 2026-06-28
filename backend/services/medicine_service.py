"""
services/medicine_service.py — Medicine & Disease Information Service
======================================================================
Module 4 | Medical Prediction API + Recommendation Engine

Responsibility:
    For MINOR diseases, load disease descriptions and precautions from the
    dataset CSVs and serve them to the prediction route.  Also provides a
    placeholder `get_allopathic_medicine()` method that returns a safe
    disclaimer — NO fake medicine names are generated.

Data sources:
    dataset/disease_prediction/symptom_Description.csv
    dataset/disease_prediction/symptom_precaution.csv

Design notes:
    - CSV files are loaded once at first use (lazy singleton pattern).
    - Lookups are O(1) via normalised-key dicts built at load time.
    - The service never raises on missing data; it returns empty values
      so callers can decide how to handle graceful degradation.
    - `get_allopathic_medicine()` intentionally returns a disclaimer.
      Real drug dispensing requires licensed clinical systems.

Usage:
    from services.medicine_service import MedicineService

    svc = MedicineService()
    info = svc.get_disease_info("Common Cold")
    print(info["description"])
    print(info["precautions"])
    print(info["medicine"])
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE         = os.path.dirname(os.path.abspath(__file__))
_BACKEND_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
_DATASET_DIR  = os.path.normpath(
    os.path.join(_BACKEND_ROOT, "..", "dataset", "disease_prediction")
)

DESCRIPTION_CSV = os.path.join(_DATASET_DIR, "symptom_Description.csv")
PRECAUTION_CSV  = os.path.join(_DATASET_DIR, "symptom_precaution.csv")

# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------

@dataclass
class DiseaseInfo:
    """
    Structured information returned for a single disease.

    Attributes
    ----------
    disease     : str        — Original disease name from the ML model.
    description : str        — Plain-text medical description.
    precautions : list[str]  — Ordered list of precautionary measures.
    medicine    : str        — Allopathic medicine guidance (placeholder).
    found       : bool       — True if the disease was found in the CSV data.
    """
    disease:     str
    description: str        = ""
    precautions: List[str]  = field(default_factory=list)
    medicine:    str        = ""
    found:       bool       = False


# ---------------------------------------------------------------------------
# Medicine Service
# ---------------------------------------------------------------------------

class MedicineService:
    """
    Provides disease descriptions, precautions, and medicine guidance
    for MINOR-severity diseases.

    The service loads the dataset CSVs lazily on first access and caches
    them for the lifetime of the process.

    Parameters
    ----------
    description_csv : str | None
        Override path to the Description CSV (useful for tests).
    precaution_csv  : str | None
        Override path to the Precaution CSV (useful for tests).
    """

    def __init__(
        self,
        description_csv: Optional[str] = None,
        precaution_csv:  Optional[str] = None,
    ) -> None:
        self._description_csv = description_csv or DESCRIPTION_CSV
        self._precaution_csv  = precaution_csv  or PRECAUTION_CSV

        # Internal caches — populated on first call to _ensure_loaded()
        self._descriptions: Dict[str, str]        = {}
        self._precautions:  Dict[str, List[str]]  = {}
        self._loaded = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_disease_info(self, disease: str) -> DiseaseInfo:
        """
        Retrieve description, precautions, and medicine info for a disease.

        Parameters
        ----------
        disease : str
            Disease name returned by the ML model (e.g. "Common Cold").

        Returns
        -------
        DiseaseInfo
            Populated dataclass.  If the disease is not found in the CSV,
            `found` is False and string fields are empty / list is empty.
        """
        self._ensure_loaded()

        norm        = self._normalise(disease)
        description = self._descriptions.get(norm, "")
        precautions = self._precautions.get(norm, [])
        found       = bool(description or precautions)

        if not found:
            logger.warning(
                "[MedicineService] Disease '%s' not found in CSV data.", disease
            )

        return DiseaseInfo(
            disease=disease,
            description=description,
            precautions=precautions,
            medicine=self.get_allopathic_medicine(disease),
            found=found,
        )

    @staticmethod
    def get_allopathic_medicine(disease: str = "") -> str:
        """
        Placeholder for allopathic medicine recommendation.

        .. important::
            This method intentionally returns a generic disclaimer.
            Do NOT populate it with made-up drug names — medicine
            dispensing requires licensed clinical decision-support
            systems and proper regulatory oversight.

        Parameters
        ----------
        disease : str
            Disease name (accepted but currently unused).

        Returns
        -------
        str
            A safe, legally neutral disclaimer.
        """
        _ = disease  # reserved for future per-disease lookup
        return "Consult physician before taking medicines."

    def get_description(self, disease: str) -> str:
        """
        Return just the description string for a disease.

        Parameters
        ----------
        disease : str

        Returns
        -------
        str  — Empty string if not found.
        """
        self._ensure_loaded()
        return self._descriptions.get(self._normalise(disease), "")

    def get_precautions(self, disease: str) -> List[str]:
        """
        Return the list of precautions for a disease.

        Parameters
        ----------
        disease : str

        Returns
        -------
        list[str]  — Empty list if not found.
        """
        self._ensure_loaded()
        return self._precautions.get(self._normalise(disease), [])

    def list_known_diseases(self) -> List[str]:
        """
        Return all disease names present in the loaded CSV data.

        Returns
        -------
        list[str]  — Sorted list of normalised disease names.
        """
        self._ensure_loaded()
        all_keys = set(self._descriptions.keys()) | set(self._precautions.keys())
        return sorted(all_keys)

    # ------------------------------------------------------------------
    # Private Helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Load CSVs on first call; no-op on subsequent calls."""
        if self._loaded:
            return
        self._load_descriptions()
        self._load_precautions()
        self._loaded = True
        logger.info(
            "[MedicineService] Loaded %d descriptions and %d precaution records.",
            len(self._descriptions),
            len(self._precautions),
        )

    def _load_descriptions(self) -> None:
        """
        Parse symptom_Description.csv into an internal dict.

        Expected columns: Disease, Description
        """
        try:
            import csv
            if not os.path.isfile(self._description_csv):
                logger.error(
                    "[MedicineService] Description CSV not found: %s",
                    self._description_csv,
                )
                return

            with open(self._description_csv, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    disease = str(row.get("Disease", "")).strip()
                    desc    = str(row.get("Description", "")).strip()
                    if disease:
                        self._descriptions[self._normalise(disease)] = desc

        except Exception as exc:
            logger.exception(
                "[MedicineService] Failed to load descriptions CSV: %s", exc
            )

    def _load_precautions(self) -> None:
        """
        Parse symptom_precaution.csv into an internal dict.

        Expected columns: Disease, Precaution_1, Precaution_2, Precaution_3, Precaution_4
        """
        try:
            import csv
            if not os.path.isfile(self._precaution_csv):
                logger.error(
                    "[MedicineService] Precaution CSV not found: %s",
                    self._precaution_csv,
                )
                return

            with open(self._precaution_csv, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                prec_columns = [
                    col for col in (reader.fieldnames or [])
                    if col.lower().startswith("precaution")
                ]
                for row in reader:
                    disease = str(row.get("Disease", "")).strip()
                    if not disease:
                        continue
                    precautions = [
                        str(row[col]).strip()
                        for col in prec_columns
                        if row.get(col) and str(row[col]).strip()
                        and str(row[col]).strip().lower() not in ("nan", "none", "")
                    ]
                    self._precautions[self._normalise(disease)] = precautions

        except Exception as exc:
            logger.exception(
                "[MedicineService] Failed to load precautions CSV: %s", exc
            )

    @staticmethod
    def _normalise(disease: str) -> str:
        """Lowercase + collapse whitespace for case-insensitive dict lookup."""
        return " ".join(disease.strip().lower().split())
