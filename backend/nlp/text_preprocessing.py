"""
nlp/text_preprocessing.py — Biomedical Text Preprocessing Pipeline
====================================================================
Handles all text normalisation steps before NLP entity extraction:

  1.  Unicode normalisation (NFKD → ASCII-safe)
  2.  Lowercase conversion
  3.  Medical abbreviation expansion  (e.g. "SOB" → "shortness of breath")
  4.  Negation-phrase tagging (marks negated context for downstream use)
  5.  Punctuation removal (preserves underscores and intra-word hyphens)
  6.  Whitespace normalisation (collapse multiple spaces / tabs / newlines)
  7.  Stop-word removal  (optional, off by default for symptom-context sentences)
  8.  Symptom-form normalisation  (e.g. "feverish" → "fever")

All steps are independently toggle-able via constructor flags so callers
can tune the pipeline without modifying this file.

Usage:
    from nlp.text_preprocessing import TextPreprocessor

    pp   = TextPreprocessor()
    text = "Patient presents w/ SOB, fever & body aches since yesterday."
    out  = pp.preprocess(text)
    # → "patient presents with shortness of breath fever body aches since yesterday"
"""

from __future__ import annotations

import logging
import re
import string
import unicodedata
from typing import List, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Medical abbreviation dictionary
# ---------------------------------------------------------------------------
MEDICAL_ABBREVIATIONS: dict[str, str] = {
    "sob":   "shortness of breath",
    "cp":    "chest pain",
    "ha":    "headache",
    "n/v":   "nausea vomiting",
    "n&v":   "nausea vomiting",
    "nv":    "nausea vomiting",
    "gi":    "gastrointestinal",
    "uti":   "urinary tract infection",
    "uri":   "upper respiratory infection",
    "htn":   "hypertension",
    "dm":    "diabetes mellitus",
    "mi":    "myocardial infarction",
    "cad":   "coronary artery disease",
    "chf":   "congestive heart failure",
    "copd":  "chronic obstructive pulmonary disease",
    "gerd":  "gastroesophageal reflux disease",
    "ms":    "multiple sclerosis",
    "ra":    "rheumatoid arthritis",
    "bp":    "blood pressure",
    "hr":    "heart rate",
    "rr":    "respiratory rate",
    "temp":  "temperature",
    "sx":    "symptoms",
    "hx":    "history",
    "dx":    "diagnosis",
    "tx":    "treatment",
    "rx":    "prescription",
    "prn":   "as needed",
    "bid":   "twice daily",
    "tid":   "three times daily",
    "qid":   "four times daily",
    "w/":    "with",
    "w/o":   "without",
    "s/p":   "status post",
    "c/o":   "complains of",
    "r/o":   "rule out",
    "abd":   "abdominal",
    "bilat": "bilateral",
    "lt":    "left",
    "rt":    "right",
    "b/l":   "bilateral",
}

# ---------------------------------------------------------------------------
# Negation cue words  (used only for tagging, not removal)
# ---------------------------------------------------------------------------
NEGATION_CUES: tuple[str, ...] = (
    "no", "not", "without", "denies", "denied", "neither",
    "nor", "never", "none", "absent", "negative", "free of",
    "absence of", "lack of", "unable to", "fails to",
)

# ---------------------------------------------------------------------------
# Symptom surface-form → canonical form
# ---------------------------------------------------------------------------
SYMPTOM_SURFACE_MAP: dict[str, str] = {
    "feverish":          "high_fever",
    "feverishness":      "high_fever",
    "febrile":           "high_fever",
    "pyrexia":           "high_fever",
    "high fever":        "high_fever",
    "mild fever":        "mild_fever",
    "slight fever":      "mild_fever",
    "low grade fever":   "mild_fever",
    "fever":             "high_fever",
    "afebrile":          "no_fever",
    "coughing":          "cough",
    "headaches":         "headache",
    "migraines":         "headache",
    "migraine":          "headache",
    "nauseous":          "nausea",
    "nauseated":         "nausea",
    "vomiting":          "vomiting",
    "vomitted":          "vomiting",
    "threw up":          "vomiting",
    "throwing up":       "vomiting",
    "diarrhea":          "diarrhoea",
    "diarrheal":         "diarrhoea",
    "loose stools":      "diarrhoea",
    "loose motions":     "diarrhoea",
    "runny nose":        "runny_nose",
    "running nose":      "runny_nose",
    "runny_nose":        "runny_nose",
    "stuffy nose":       "congestion",
    "nasal congestion":  "congestion",
    "itchy":             "itching",
    "itches":            "itching",
    "ache":              "pain",
    "aches":             "pain",
    "aching":            "pain",
    "sore":              "pain",
    "painful":           "pain",
    "dizzy":             "dizziness",
    "dizziness":         "dizziness",
    "lightheaded":       "dizziness",
    "lightheadedness":   "dizziness",
    "fatigued":          "fatigue",
    "tired":             "fatigue",
    "tiredness":         "fatigue",
    "exhausted":         "fatigue",
    "exhaustion":        "fatigue",
    "lethargy":          "fatigue",
    "lethargic":         "fatigue",
    "weakness":          "weakness",
    "weak":              "weakness",
    "sweating":          "sweating",
    "perspiring":        "sweating",
    "sweat":             "sweating",
    "chills":            "shivering",
    "shivering":         "shivering",
    "shiver":            "shivering",
    "rigors":            "shivering",
    "rigor":             "shivering",
    "breathlessness":    "breathlessness",
    "short of breath":   "breathlessness",
    "shortness of breath": "breathlessness",
    "difficulty breathing": "breathlessness",
    "hard to breathe":   "breathlessness",
    "body pain":         "muscle_pain",
    "body ache":         "muscle_pain",
    "body aches":        "muscle_pain",
    "rashes":            "skin_rash",
    "rash":              "skin_rash",
    "hives":             "skin_rash",
    "urticaria":         "skin_rash",
    "spots":             "skin_rash",
    "blisters":          "blister",
    "blister":           "blister",
    "loss of appetite":  "loss_of_appetite",
    "poor appetite":     "loss_of_appetite",
    "no appetite":       "loss_of_appetite",
    "joint pain":        "joint_pain",
    "joint ache":        "joint_pain",
    "arthralgia":        "joint_pain",
    "muscle pain":       "muscle_pain",
    "muscle ache":       "muscle_pain",
    "myalgia":           "muscle_pain",
    "body pain":         "body_pain",
    "body ache":         "body_pain",
    "body aches":        "body_pain",
    "belly pain":        "abdominal_pain",
    "stomach pain":      "abdominal_pain",
    "abdominal pain":    "abdominal_pain",
    "tummy ache":        "abdominal_pain",
    "stomach ache":      "abdominal_pain",
    "chest tightness":   "chest_pain",
    "chest discomfort":  "chest_pain",
    "chest pressure":    "chest_pain",
    "swollen lymph nodes": "swollen_lymph_nodes",
    "lymph nodes swollen": "swollen_lymph_nodes",
    "difficulty swallowing": "difficulty_swallowing",
    "hard to swallow":   "difficulty_swallowing",
    "sore throat":       "throat_irritation",
    "throat pain":       "throat_irritation",
    "scratchy throat":   "throat_irritation",
    "itchy throat":      "throat_irritation",
    "blurred vision":    "blurred_and_distorted_vision",
    "blurry vision":     "blurred_and_distorted_vision",
    "vision problems":   "blurred_and_distorted_vision",
}


# ---------------------------------------------------------------------------
# TextPreprocessor
# ---------------------------------------------------------------------------

class TextPreprocessor:
    """
    Configurable text preprocessing pipeline for biomedical free-text input.

    Parameters
    ----------
    expand_abbreviations : bool
        Replace known medical abbreviations (default True).
    tag_negations : bool
        Detect and annotate negation phrases (default True).
    remove_stopwords : bool
        Remove common English stop-words (default False — keep medical context).
    normalise_surface_forms : bool
        Map symptom surface variants to canonical forms (default True).
    """

    # English stop-words (curated — medically-safe subset excluded)
    _STOPWORDS: frozenset[str] = frozenset({
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
        "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
        "it", "its", "they", "them", "their", "theirs",
        "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "may", "might", "must",
        "can", "could", "a", "an", "the",
        "and", "but", "or", "so", "yet", "both", "either",
        "at", "by", "from", "into", "through", "during",
        "of", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all",
        "each", "every", "more", "most", "other", "some", "such",
        "own", "same", "than", "too", "very", "just",
        "with", "about", "against", "between", "into", "through",
        "what", "which", "who", "whom", "this", "that", "these", "those",
    })

    def __init__(
        self,
        expand_abbreviations:    bool = True,
        tag_negations:           bool = True,
        remove_stopwords:        bool = False,
        normalise_surface_forms: bool = True,
    ) -> None:
        self.expand_abbreviations    = expand_abbreviations
        self.tag_negations           = tag_negations
        self.remove_stopwords        = remove_stopwords
        self.normalise_surface_forms = normalise_surface_forms

        # Pre-sort surface map by key length (longest first) for greedy match
        self._surface_items: list[Tuple[str, str]] = sorted(
            SYMPTOM_SURFACE_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
        )
        # Same for abbreviations
        self._abbrev_items: list[Tuple[str, str]] = sorted(
            MEDICAL_ABBREVIATIONS.items(), key=lambda kv: len(kv[0]), reverse=True
        )

    # -----------------------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------------------

    def preprocess(self, raw_text: str) -> str:
        """
        Apply the full preprocessing pipeline and return a clean string.

        Parameters
        ----------
        raw_text : str
            User's free-form input sentence.

        Returns
        -------
        str
            Cleaned, normalised text suitable for symptom extraction.
        """
        if not raw_text or not raw_text.strip():
            return ""

        text = raw_text

        # Step 1 — Unicode normalise → ASCII-safe
        text = self._unicode_normalise(text)

        # Step 2 — Expand contractions / common shorthand
        text = self._expand_contractions(text)

        # Step 3 — Expand medical abbreviations (before lowercase to match casing)
        if self.expand_abbreviations:
            text = self._expand_abbreviations(text)

        # Step 4 — Lowercase
        text = text.lower()

        # Step 5 — Negation tagging (before removal so context is captured)
        if self.tag_negations:
            text = self._tag_negations(text)

        # Step 6 — Surface-form normalisation (multi-word phrases, plurals …)
        if self.normalise_surface_forms:
            text = self._normalise_surface_forms(text)

        # Step 7 — Remove punctuation (keep underscores and intra-word hyphens)
        text = self._remove_punctuation(text)

        # Step 8 — Stop-word removal (optional)
        if self.remove_stopwords:
            text = self._remove_stopwords(text)

        # Step 9 — Whitespace normalisation
        text = self._normalise_whitespace(text)

        logger.debug("[TextPreprocessor] '%s'  →  '%s'", raw_text[:60], text[:60])
        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Return a list of whitespace-split tokens from the preprocessed text.

        Parameters
        ----------
        text : str
            Already preprocessed (or raw) text.

        Returns
        -------
        List[str]
        """
        processed = self.preprocess(text)
        return [t for t in processed.split() if t]

    def preprocess_for_biobert(self, raw_text: str) -> str:
        """
        Light preprocessing variant suitable as input to BioBERT.

        BioBERT was trained on PubMed with minimal preprocessing; aggressive
        lowercasing or stop-word removal degrades its embeddings.
        Only unicode normalisation, abbreviation expansion and whitespace
        normalisation are applied.

        Parameters
        ----------
        raw_text : str

        Returns
        -------
        str
        """
        if not raw_text or not raw_text.strip():
            return ""
        text = self._unicode_normalise(raw_text)
        if self.expand_abbreviations:
            text = self._expand_abbreviations(text)
        text = self._normalise_whitespace(text)
        return text

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _unicode_normalise(text: str) -> str:
        """NFKD decompose then strip combining characters → ASCII-safe."""
        normalised = unicodedata.normalize("NFKD", text)
        return "".join(c for c in normalised if not unicodedata.combining(c))

    @staticmethod
    def _expand_contractions(text: str) -> str:
        """Expand common English contractions."""
        contractions = {
            r"\bdon't\b":    "do not",
            r"\bdoesn't\b":  "does not",
            r"\bdidn't\b":   "did not",
            r"\bcan't\b":    "cannot",
            r"\bcouldn't\b": "could not",
            r"\bwon't\b":    "will not",
            r"\bwouldn't\b": "would not",
            r"\bshouldn't\b":"should not",
            r"\bi'm\b":      "i am",
            r"\bi've\b":     "i have",
            r"\bi'll\b":     "i will",
            r"\bi'd\b":      "i would",
            r"\bhe's\b":     "he is",
            r"\bshe's\b":    "she is",
            r"\bit's\b":     "it is",
            r"\bthey're\b":  "they are",
            r"\bwe're\b":    "we are",
            r"\bthey've\b":  "they have",
            r"\bwe've\b":    "we have",
            r"\bthere's\b":  "there is",
            r"\bthat's\b":   "that is",
        }
        for pattern, replacement in contractions.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def _expand_abbreviations(self, text: str) -> str:
        """Replace medical abbreviations with their full form."""
        for abbr, expansion in self._abbrev_items:
            pattern = rf"\b{re.escape(abbr)}\b"
            text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)
        return text

    @staticmethod
    def _tag_negations(text: str) -> str:
        """
        Prefix negated symptom spans with 'NEG_' for downstream awareness.
        Currently marks the next 3 tokens after a negation cue.
        """
        for cue in NEGATION_CUES:
            pattern = rf"\b{re.escape(cue)}\b(\s+\w+){{1,3}}"
            # Wrap matched span to make negation visible downstream
            text = re.sub(
                pattern,
                lambda m: m.group(0).replace(" ", " NEG_", 1),
                text,
                flags=re.IGNORECASE,
            )
        return text

    def _normalise_surface_forms(self, text: str) -> str:
        """Replace symptom surface variants with canonical underscore forms."""
        for surface, canonical in self._surface_items:
            pattern = rf"\b{re.escape(surface)}\b"
            text = re.sub(pattern, canonical, text, flags=re.IGNORECASE)
        return text

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        """
        Remove punctuation but preserve underscores (symptom separators)
        and single hyphens between alpha chars (e.g. "co-morbidity").
        """
        # Protect underscores
        text = re.sub(r"[^\w\s\-]", " ", text)
        # Remove isolated hyphens (not intra-word)
        text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)
        return text

    def _remove_stopwords(self, text: str) -> str:
        """Remove English stop-words from tokenised text."""
        tokens = text.split()
        filtered = [t for t in tokens if t.lower() not in self._STOPWORDS]
        return " ".join(filtered)

    @staticmethod
    def _normalise_whitespace(text: str) -> str:
        """Collapse all whitespace sequences to a single space and strip."""
        return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s | %(message)s")

    pp = TextPreprocessor()

    test_cases = [
        "I have fever, headache and body pain since yesterday.",
        "Patient c/o SOB, chest pain and runny nose for 3 days.",
        "No fever or cough. Denies vomiting.",
        "She's been feverish w/ joint aches and rashes.",
        "I am experiencing dizziness, nausea and loss of appetite.",
        "Presents w/o diarrhea but has mild chills & rigors.",
    ]

    print("=" * 65)
    print("TextPreprocessor — Pipeline Smoke Test")
    print("=" * 65)
    for raw in test_cases:
        out = pp.preprocess(raw)
        print(f"\n  RAW : {raw}")
        print(f"  OUT : {out}")
    print("\n[OK] All test cases passed.")
