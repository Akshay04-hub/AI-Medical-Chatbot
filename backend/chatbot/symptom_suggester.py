"""
chatbot/symptom_suggester.py — Follow-Up Symptom Suggester
===========================================================
Given the top-N disease predictions from the ML model and the symptoms
already collected, this module suggests a short list of follow-up symptoms
the user may have — without any LLM, external API, or new ML model.

Algorithm (pure Python / pandas)
---------------------------------
1.  On first call, load dataset.csv and build a disease→symptoms lookup
    table:  { "Malaria": {"high_fever","chills","vomiting",...}, ... }
    This is lazy-loaded once and cached as a module-level dict.

2.  For each top-N disease candidate (ordered by confidence):
    - Retrieve the symptom set for that disease.
    - Remove symptoms the user has already provided.
    - Score remaining symptoms by the number of top-N diseases they
      appear in (frequency weighting).

3.  Return the top-K highest-frequency unseen symptoms as suggestion list.

Output
------
A list of human-readable symptom strings (spaces, not underscores), e.g.:
    ["headache", "body pain", "vomiting", "chills", "cough"]

Constraints
-----------
- No modification to BioBERT, ML model, or NLP pipeline.
- Loads dataset.csv (which is already used by the training pipeline).
- Thread-safe via module-level cache populated once.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Set

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
_HERE         = os.path.dirname(os.path.abspath(__file__))
_BACKEND_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
_DATASET_PATH = os.path.normpath(
    os.path.join(_BACKEND_ROOT, "..", "dataset", "disease_prediction", "dataset.csv")
)

# Default number of suggestions to return
DEFAULT_TOP_K = 6


# ---------------------------------------------------------------------------
# Lazy-loaded disease→symptoms lookup
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _build_disease_symptom_map() -> Dict[str, Set[str]]:
    """
    Build and cache a dict mapping each disease name to its full set of
    symptom strings (normalised: lowercase, underscores replaced by spaces).

    This reads dataset.csv once per process lifetime.
    """
    if not os.path.isfile(_DATASET_PATH):
        logger.warning(
            "[SymptomSuggester] dataset.csv not found at %s. "
            "Suggestions will be empty.",
            _DATASET_PATH,
        )
        return {}

    df = pd.read_csv(_DATASET_PATH)
    # Symptom columns are Symptom_1 … Symptom_17 (or similar naming)
    sym_cols = [c for c in df.columns if c.lower().startswith("symptom")]

    disease_symptom_map: Dict[str, Set[str]] = {}

    for _, row in df.iterrows():
        disease = str(row.get("Disease", "")).strip()
        if not disease:
            continue

        symptoms: Set[str] = set()
        for col in sym_cols:
            val = row.get(col, "")
            if isinstance(val, str):
                cleaned = val.strip().lower().replace("_", " ")
                if cleaned and cleaned != "nan":
                    symptoms.add(cleaned)

        if disease not in disease_symptom_map:
            disease_symptom_map[disease] = set()
        disease_symptom_map[disease].update(symptoms)

    logger.info(
        "[SymptomSuggester] Disease→symptom map built: %d diseases.",
        len(disease_symptom_map),
    )
    return disease_symptom_map


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def suggest_symptoms(
    top_predictions: List[dict],
    already_collected: List[str],
    top_k: int = DEFAULT_TOP_K,
) -> List[str]:
    """
    Return a ranked list of follow-up symptoms to ask the user about.

    Parameters
    ----------
    top_predictions : list[dict]
        The ``predictions`` list from DiseasePredictor.predict(), e.g.:
        [{"disease": "Malaria", "confidence_pct": 52.3, ...}, ...]
        Must be ordered by descending confidence.

    already_collected : list[str]
        Symptoms the user has already provided (underscore or space form).
        These are excluded from suggestions.

    top_k : int
        Maximum number of suggestions to return.

    Returns
    -------
    list[str]
        Up to *top_k* symptom strings (human-readable, space-separated).
        Empty list if no useful suggestions found.
    """
    disease_map = _build_disease_symptom_map()
    if not disease_map or not top_predictions:
        return []

    # Normalise already-collected symptoms for comparison
    # Accept both underscore and space forms
    collected_norm: Set[str] = {
        s.strip().lower().replace("_", " ")
        for s in already_collected
        if s and s.strip()
    }

    # Score candidate symptoms by frequency across top-N candidate diseases
    freq: Counter = Counter()

    for pred in top_predictions:
        disease_name = pred.get("disease", "")
        sym_set = disease_map.get(disease_name, set())
        for sym in sym_set:
            if sym not in collected_norm and sym:
                freq[sym] += 1

    # Return top_k by frequency (ties broken alphabetically for stability)
    ranked = sorted(freq.keys(), key=lambda s: (-freq[s], s))
    suggestions = ranked[:top_k]

    logger.debug(
        "[SymptomSuggester] Suggestions for diseases=%s already=%s → %s",
        [p.get("disease") for p in top_predictions],
        list(collected_norm),
        suggestions,
    )
    return suggestions
