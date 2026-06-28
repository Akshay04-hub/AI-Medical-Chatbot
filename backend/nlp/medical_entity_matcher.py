"""
nlp/medical_entity_matcher.py — Symptom Vocabulary Fuzzy Matcher
=================================================================
Matches free-text tokens / candidate phrases against the authoritative
symptom vocabulary loaded from  backend/models/symptom_list.joblib.

Matching Strategy (3 passes, ordered by confidence):
  1. Exact match        — token equals a vocabulary entry exactly.
  2. Prefix/suffix      — token is a prefix or suffix of an entry or vice-versa.
  3. Fuzzy match (RapidFuzz / SequenceMatcher)
       – Only accepted if similarity ≥ FUZZY_THRESHOLD (default 80 %).
       – Uses token_sort_ratio to handle word-order variance.

Unknown tokens that fail all passes are silently discarded — callers
receive only valid, vocabulary-matched symptoms.

Usage:
    from nlp.medical_entity_matcher import MedicalEntityMatcher

    matcher  = MedicalEntityMatcher()         # loads symptom_list.joblib
    symptoms = matcher.match(["fever", "hedache", "body_pain", "xyz123"])
    # → ["fever", "headache", "body_pain"]    (hedache fuzzy-matched)
"""

from __future__ import annotations

import logging
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import joblib

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE      = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "models"))
SYMPTOM_LIST_FILE = os.path.join(MODELS_DIR, "symptom_list.joblib")

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
FUZZY_THRESHOLD       = 80    # minimum similarity score (0–100) for fuzzy accept
MIN_TOKEN_LENGTH      = 3     # tokens shorter than this are always skipped
NEG_PREFIX            = "neg_"# tokens starting with this are negated → ignored


# ---------------------------------------------------------------------------
# Fuzzy backend selection (RapidFuzz preferred, stdlib fallback)
# ---------------------------------------------------------------------------
try:
    from rapidfuzz import fuzz as _rfuzz, process as _rfprocess
    _RAPIDFUZZ_AVAILABLE = True
    logger.debug("[MedicalEntityMatcher] RapidFuzz available — using fast scorer.")
except ImportError:
    from difflib import SequenceMatcher
    _RAPIDFUZZ_AVAILABLE = False
    logger.debug("[MedicalEntityMatcher] RapidFuzz not found — using stdlib fallback.")


def _fuzzy_score(a: str, b: str) -> float:
    """
    Return similarity score 0–100 between strings a and b.
    Uses RapidFuzz token_sort_ratio when available, SequenceMatcher otherwise.
    """
    if _RAPIDFUZZ_AVAILABLE:
        return _rfuzz.token_sort_ratio(a, b)
    else:
        ratio = SequenceMatcher(None, a, b).ratio()
        return ratio * 100


def _fuzzy_best_match(query: str, vocabulary: list[str]) -> Tuple[Optional[str], float]:
    """
    Return (best_match, score) from vocabulary for query.
    score is in [0, 100].
    """
    if _RAPIDFUZZ_AVAILABLE:
        result = _rfprocess.extractOne(query, vocabulary, scorer=_rfuzz.token_sort_ratio)
        if result is None:
            return None, 0.0
        match, score, _ = result
        return match, float(score)
    else:
        best_match = None
        best_score = 0.0
        for entry in vocabulary:
            score = _fuzzy_score(query, entry)
            if score > best_score:
                best_score = score
                best_match = entry
        return best_match, best_score


# ---------------------------------------------------------------------------
# MedicalEntityMatcher
# ---------------------------------------------------------------------------

class MedicalEntityMatcher:
    """
    Matches candidate symptom strings against the model's symptom vocabulary.

    Parameters
    ----------
    symptom_list_path : str
        Path to symptom_list.joblib (default: backend/models/symptom_list.joblib).
    fuzzy_threshold : int
        Minimum similarity score [0, 100] to accept a fuzzy match (default 80).
    min_token_length : int
        Tokens shorter than this are immediately skipped (default 3).
    """

    def __init__(
        self,
        symptom_list_path: str  = SYMPTOM_LIST_FILE,
        fuzzy_threshold:   int  = FUZZY_THRESHOLD,
        min_token_length:  int  = MIN_TOKEN_LENGTH,
    ) -> None:
        self.symptom_list_path = symptom_list_path
        self.fuzzy_threshold   = fuzzy_threshold
        self.min_token_length  = min_token_length

        self._vocabulary: List[str]        = []   # canonical forms (loaded from joblib)
        self._vocab_set:  frozenset[str]   = frozenset()
        self._loaded: bool                 = False

    # -----------------------------------------------------------------------
    # Loading
    # -----------------------------------------------------------------------

    def load(self) -> "MedicalEntityMatcher":
        """Load symptom vocabulary from joblib file (idempotent)."""
        if self._loaded:
            return self

        if not os.path.isfile(self.symptom_list_path):
            raise FileNotFoundError(
                f"[MedicalEntityMatcher] symptom_list.joblib not found at:\n"
                f"  {self.symptom_list_path}\n"
                "Please ensure Module 2 (ML training) has completed successfully."
            )

        raw: list = joblib.load(self.symptom_list_path)
        # Canonicalise — always lowercase, underscored
        self._vocabulary = [self._canonicalise(s) for s in raw if isinstance(s, str) and s]
        self._vocab_set  = frozenset(self._vocabulary)
        self._loaded     = True
        logger.info(
            "[MedicalEntityMatcher] Loaded %d symptoms from vocabulary.",
            len(self._vocabulary),
        )
        return self

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def match(self, candidates: List[str]) -> List[str]:
        """
        Match a list of candidate symptom strings against the vocabulary.

        Parameters
        ----------
        candidates : List[str]
            Raw or preprocessed symptom tokens / phrases.
            May include duplicates; output is deduplicated and order-preserving.

        Returns
        -------
        List[str]
            Validated symptom strings that exist in the vocabulary.
            Unknown tokens are silently dropped.
        """
        self._ensure_loaded()

        matched: List[str]  = []
        seen:    set[str]   = set()

        for raw in candidates:
            canon = self._canonicalise(raw)

            # Skip negated tokens
            if canon.startswith(NEG_PREFIX):
                logger.debug("  [skip-negated]  %s", raw)
                continue

            # Skip very short tokens (noise)
            if len(canon) < self.min_token_length:
                logger.debug("  [skip-short]    %s", raw)
                continue

            result, method = self._find_best(canon)

            if result and result not in seen:
                seen.add(result)
                matched.append(result)
                logger.debug("  [%-10s]  %s  →  %s", method, raw, result)
            elif not result:
                logger.debug("  [no-match]      %s", raw)

        return matched

    def match_text(self, preprocessed_text: str) -> List[str]:
        """
        Convenience method: tokenise preprocessed text then match.

        Parameters
        ----------
        preprocessed_text : str
            Output of TextPreprocessor.preprocess() — lowercased, cleaned.

        Returns
        -------
        List[str]
        """
        tokens = preprocessed_text.split()
        return self.match(tokens)

    def match_phrases(self, phrases: List[str]) -> List[str]:
        """
        Match multi-word phrases (e.g. ["body pain", "runny nose"]).
        Each phrase is first canonicalised to underscore form then matched.

        Parameters
        ----------
        phrases : List[str]

        Returns
        -------
        List[str]
        """
        return self.match(phrases)

    def get_vocabulary(self) -> List[str]:
        """Return the full loaded symptom vocabulary (sorted)."""
        self._ensure_loaded()
        return list(sorted(self._vocabulary))

    def get_match_report(self, candidates: List[str]) -> List[Dict]:
        """
        Detailed match report for debugging / transparency.

        Returns
        -------
        List[Dict] with keys: candidate, canonical, matched_to, score, method
        """
        self._ensure_loaded()
        report = []
        for raw in candidates:
            canon = self._canonicalise(raw)
            if canon.startswith(NEG_PREFIX) or len(canon) < self.min_token_length:
                report.append({
                    "candidate": raw, "canonical": canon,
                    "matched_to": None, "score": 0, "method": "skipped",
                })
                continue
            result, method = self._find_best(canon)
            score = 100 if method == "exact" else (
                self._fuzzy_score_pair(canon, result) if result else 0
            )
            report.append({
                "candidate":  raw,
                "canonical":  canon,
                "matched_to": result,
                "score":      score,
                "method":     method,
            })
        return report

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _canonicalise(raw: str) -> str:
        """
        Convert a raw symptom string to the canonical underscore_lower form
        used in symptom_list.joblib.

        e.g. "Body Pain" → "body_pain",  "runny  nose" → "runny_nose"
        """
        if not isinstance(raw, str):
            return ""
        text = raw.strip().lower()
        text = re.sub(r"[\s\-]+", "_", text)       # spaces/hyphens → underscore
        text = re.sub(r"[^a-z0-9_]", "", text)     # strip special chars
        text = re.sub(r"_+", "_", text).strip("_") # collapse underscores
        return text

    def _find_best(self, canon: str) -> Tuple[Optional[str], str]:
        """
        Run the 3-pass matching strategy.

        Returns
        -------
        (matched_entry | None, method_name)
        """
        # Pass 1 — Exact
        if canon in self._vocab_set:
            return canon, "exact"

        # Pass 2 — Prefix / suffix containment
        partial = self._prefix_suffix_match(canon)
        if partial:
            return partial, "partial"

        # Pass 3 — Fuzzy
        best, score = _fuzzy_best_match(canon, self._vocabulary)
        if best and score >= self.fuzzy_threshold:
            return best, f"fuzzy({score:.0f})"

        return None, "no-match"

    def _prefix_suffix_match(self, canon: str) -> Optional[str]:
        """
        Accept if:
          - canon starts with a vocab entry (candidate is more specific)
          - a vocab entry starts with canon (candidate is a prefix of entry)
        Length guard: both strings must be at least 4 characters to avoid
        spurious short prefix collisions.
        """
        if len(canon) < 4:
            return None
        for entry in self._vocabulary:
            if len(entry) < 4:
                continue
            if canon.startswith(entry) or entry.startswith(canon):
                # Accept only if overlap is substantial (≥ 70% of longer string)
                overlap = min(len(canon), len(entry))
                longer  = max(len(canon), len(entry))
                if overlap / longer >= 0.70:
                    return entry
        return None

    @staticmethod
    def _fuzzy_score_pair(a: str, b: str) -> float:
        return _fuzzy_score(a, b)


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s | %(message)s")

    print("=" * 65)
    print("MedicalEntityMatcher — Smoke Test")
    print("=" * 65)

    matcher = MedicalEntityMatcher()
    matcher.load()
    vocab = matcher.get_vocabulary()
    print(f"\n[OK] Vocabulary loaded: {len(vocab)} symptoms")
    print(f"     Sample: {vocab[:8]}")

    test_candidates = [
        "fever",          # exact
        "hedache",        # fuzzy → headache
        "body_pain",      # exact
        "coughing",       # fuzzy → cough
        "runny_nose",     # likely exact
        "xyz123",         # no match
        "NEG_fever",      # negated → skipped
        "ab",             # too short → skipped
        "skin_rash",      # exact
        "vomitting",      # fuzzy → vomiting
    ]

    print(f"\n[TEST] Matching {len(test_candidates)} candidates …\n")
    results = matcher.match(test_candidates)
    print(f"\n[OK] Matched symptoms: {results}")

    print("\n[REPORT] Detailed match report:")
    report = matcher.get_match_report(test_candidates)
    print(f"  {'Candidate':<20} {'→ Matched':<25} {'Method':<15} {'Score'}")
    print("  " + "-" * 70)
    for row in report:
        print(
            f"  {row['candidate']:<20} {str(row['matched_to']):<25} "
            f"{row['method']:<15} {row['score']}"
        )
