"""
nlp/symptom_extractor.py — BioBERT NLP Symptom Extraction Pipeline
====================================================================
This is the main orchestrator for Module 3.  It wires together:

  TextPreprocessor  →  BioBERT Embeddings  →  MedicalEntityMatcher
                    ↘ (n-gram phrase extractor)

Pipeline steps
--------------
  1.  Preprocess raw text  (TextPreprocessor)
  2.  Tokenise into words and candidate n-gram phrases
  3.  Use BioBERT token embeddings to score candidate medical phrases
      against known symptom vectors (cosine similarity gate)
  4.  Run MedicalEntityMatcher to fuzzy-match remaining candidates
  5.  Deduplicate and sort matched symptoms
  6.  Feed matched symptoms into DiseasePredictor (existing ML model)
  7.  Return structured JSON-ready prediction dict

Symptom extraction is BioBERT-assisted, not pure NER:
  - BioBERT embeddings provide contextual medical relevance scoring
  - Fuzzy vocabulary matching provides robust recall for misspellings
  - The two approaches are complementary and run in parallel

Usage (programmatic):
    from nlp.symptom_extractor import SymptomExtractor

    extractor = SymptomExtractor()
    result = extractor.extract_and_predict("I have fever and headache")
    print(result)

Usage (CLI):
    python -m nlp.symptom_extractor
    # → prompts for input, prints JSON

    python -m nlp.symptom_extractor "I have fever and headache"
    # → prints JSON directly
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path helpers — make backend/ importable regardless of CWD
# ---------------------------------------------------------------------------
_HERE         = os.path.dirname(os.path.abspath(__file__))
_BACKEND_ROOT = os.path.normpath(os.path.join(_HERE, ".."))

if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
MAX_NGRAM_SIZE         = 4     # extract up to 4-word candidate phrases
BIOBERT_SIMILARITY_THR = 0.55  # cosine sim threshold for BioBERT pre-filter
MIN_SYMPTOM_TOKEN_LEN  = 3     # ignore single tokens shorter than this

# ---------------------------------------------------------------------------
# Confidence Threshold (mirrored from ml/predict.py via import at call time)
# ---------------------------------------------------------------------------
# The single source of truth is CONFIDENCE_THRESHOLD in ml/predict.py.
# Here we define a local alias used only as a fallback default so that
# the module remains importable even before the ML layer is initialised.
_CONFIDENCE_THRESHOLD_DEFAULT = 80.0   # percent — keep in sync with predict.py

# ---------------------------------------------------------------------------
# Lazy-loaded sub-components (import inside methods for graceful degradation)
# ---------------------------------------------------------------------------


class SymptomExtractor:
    """
    End-to-end symptom extraction and disease prediction pipeline.

    Parameters
    ----------
    use_biobert : bool
        If True (default), use BioBERT embeddings as a relevance filter.
        Set to False for unit tests or environments without torch/transformers.
    fuzzy_threshold : int
        Minimum fuzzy-match similarity [0–100] for vocabulary acceptance.
    top_n_diseases : int
        Number of disease predictions to include in the output.
    """

    def __init__(
        self,
        use_biobert:       bool = True,
        fuzzy_threshold:   int  = 80,
        top_n_diseases:    int  = 3,
    ) -> None:
        self.use_biobert     = use_biobert
        self.fuzzy_threshold = fuzzy_threshold
        self.top_n_diseases  = top_n_diseases

        # Sub-components (lazy-loaded on first use)
        self._preprocessor: Any = None
        self._matcher:      Any = None
        self._predictor:    Any = None
        self._biobert_tok:  Any = None
        self._biobert_mdl:  Any = None
        self._biobert_dev:  Any = None

        # Pre-computed symptom embeddings (populated after first biobert load)
        self._symptom_embeddings: Optional[np.ndarray] = None
        self._symptom_vocab:      List[str] = []

        self._ready = False

    # -----------------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------------

    def _init(self) -> None:
        """Lazy one-time initialisation of all sub-components."""
        if self._ready:
            return

        # 1 — Text preprocessor
        from nlp.text_preprocessing import TextPreprocessor
        self._preprocessor = TextPreprocessor(
            expand_abbreviations    = True,
            tag_negations           = True,
            remove_stopwords        = False,
            normalise_surface_forms = True,
        )
        logger.info("[SymptomExtractor] TextPreprocessor ready.")

        # 2 — Vocabulary matcher
        from nlp.medical_entity_matcher import MedicalEntityMatcher
        self._matcher = MedicalEntityMatcher(fuzzy_threshold=self.fuzzy_threshold)
        self._matcher.load()
        self._symptom_vocab = self._matcher.get_vocabulary()
        logger.info(
            "[SymptomExtractor] MedicalEntityMatcher ready (%d symptoms).",
            len(self._symptom_vocab),
        )

        # 3 — BioBERT (optional)
        if self.use_biobert:
            self._load_biobert()

        # 4 — Disease predictor (existing ML model — DO NOT RETRAIN)
        from ml.predict import DiseasePredictor
        self._predictor = DiseasePredictor(top_n=self.top_n_diseases)
        # Trigger lazy load of the model artefacts now
        self._predictor._ensure_loaded()
        logger.info("[SymptomExtractor] DiseasePredictor (best_model.joblib) ready.")

        self._ready = True

    def _load_biobert(self) -> None:
        """Load BioBERT and pre-compute symptom embeddings."""
        try:
            import torch
            from nlp.biobert_loader import get_biobert, get_biobert_device

            self._biobert_tok, self._biobert_mdl = get_biobert()
            self._biobert_dev = get_biobert_device()
            logger.info("[SymptomExtractor] BioBERT loaded on device: %s", self._biobert_dev)

            # Pre-compute embeddings for all known symptoms
            self._symptom_embeddings = self._embed_texts(
                self._symptom_vocab, batch_size=64
            )
            logger.info(
                "[SymptomExtractor] Symptom embeddings pre-computed: shape %s",
                self._symptom_embeddings.shape,
            )
        except Exception as exc:
            logger.warning(
                "[SymptomExtractor] BioBERT unavailable (%s). Falling back to matcher-only.", exc
            )
            self.use_biobert          = False
            self._biobert_tok         = None
            self._biobert_mdl         = None
            self._symptom_embeddings  = None

    # -----------------------------------------------------------------------
    # Main public API
    # -----------------------------------------------------------------------

    def extract_symptoms(self, raw_text: str) -> List[str]:
        """
        Extract a list of validated symptom strings from free-text input.

        Parameters
        ----------
        raw_text : str
            User's natural language input.

        Returns
        -------
        List[str]
            Deduplicated list of symptoms confirmed in the vocabulary.
            Empty list if no valid symptoms found.
        """
        self._init()

        if not raw_text or not raw_text.strip():
            return []

        # Step 1 — Preprocess (full pipeline for matcher + light for BioBERT)
        clean_text     = self._preprocessor.preprocess(raw_text)
        biobert_input  = self._preprocessor.preprocess_for_biobert(raw_text)

        logger.debug("[SymptomExtractor] Preprocessed: '%s'", clean_text)

        # Step 2 — Generate candidate n-gram phrases
        candidates = self._generate_candidates(clean_text)
        logger.debug("[SymptomExtractor] Candidates (%d): %s", len(candidates), candidates)

        # Step 3 — BioBERT relevance pre-filter (if enabled)
        if self.use_biobert and self._symptom_embeddings is not None:
            candidates = self._biobert_filter(candidates, biobert_input)
            logger.debug(
                "[SymptomExtractor] After BioBERT filter (%d): %s",
                len(candidates), candidates,
            )

        # Step 4 — Fuzzy vocabulary matching
        matched = self._matcher.match(candidates)

        logger.info("[SymptomExtractor] Extracted symptoms: %s", matched)
        return matched

    def extract_and_predict(self, raw_text: str) -> Dict[str, Any]:
        """
        Full pipeline: text → symptoms → disease prediction.

        Parameters
        ----------
        raw_text : str
            Natural language sentence from the user.

        Returns
        -------
        dict  (JSON-serialisable) with keys:

        On HIGH_CONFIDENCE (top-1 confidence ≥ 80 %):
            status          : "HIGH_CONFIDENCE"
            disease         : str   — top-1 disease name
            confidence      : float — confidence percentage (top-1)
            symptoms        : list  — extracted and validated symptoms
            all_predictions : list  — top-N ranked predictions with details
            model_info      : dict  — model name and CV accuracy
            processing_ms   : float — wall-clock time in milliseconds
            error           : str | None — set on failure

        On LOW_CONFIDENCE (top-1 confidence < 80 %):
            status              : "LOW_CONFIDENCE"
            message             : str  — human-readable explanation
            confidence          : float
            recognized_symptoms : list — symptoms the model understood
            processing_ms       : float
        """
        self._init()
        t0 = time.perf_counter()

        # ── Import the single-source-of-truth threshold from the ML layer ─────
        # Importing here (not at module level) keeps this module importable
        # even if the ML layer has not been initialised yet.
        try:
            from ml.predict import CONFIDENCE_THRESHOLD
        except ImportError:
            # Fallback to the local default if ml.predict is unavailable
            CONFIDENCE_THRESHOLD = _CONFIDENCE_THRESHOLD_DEFAULT

        result: Dict[str, Any] = {
            "status":          None,
            "disease":         None,
            "confidence":      None,
            "symptoms":        [],
            "all_predictions": [],
            "model_info":      {},
            "processing_ms":   None,
            "error":           None,
        }

        try:
            # ── Extract symptoms ────────────────────────────────────────────
            symptoms = self.extract_symptoms(raw_text)
            result["symptoms"] = symptoms

            if not symptoms:
                result["error"] = (
                    "No recognisable symptoms found in the input. "
                    "Please describe your symptoms in more detail."
                )
                result["processing_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return result

            # ── Predict disease (ML model is NOT modified) ───────────────
            prediction = self._predictor.predict(symptoms)

            preds              = prediction.get("predictions", [])
            low_confidence     = prediction.get("low_confidence", False)
            top1_confidence    = preds[0]["confidence_pct"] if preds else 0.0

            # ── Confidence threshold gate ───────────────────────────────
            # When the ML model's top-1 probability is below CONFIDENCE_THRESHOLD
            # (80 %) we MUST NOT display a disease name.  Instead we return a
            # structured LOW_CONFIDENCE response that prompts the user to
            # provide more symptoms.  The trained model is unchanged; only the
            # presentation layer is gated here.
            if low_confidence:
                logger.info(
                    "[SymptomExtractor] LOW_CONFIDENCE: top-1=%.2f%% < threshold=%.0f%%. "
                    "Suppressing disease name.",
                    top1_confidence,
                    CONFIDENCE_THRESHOLD,
                )
                result["processing_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    # Required LOW_CONFIDENCE response structure
                    "status":               "LOW_CONFIDENCE",
                    "message":              (
                        "I am not confident enough to identify the disease. "
                        "Please provide more symptoms."
                    ),
                    "confidence":           top1_confidence,
                    "recognized_symptoms":  prediction.get("recognised_symptoms", symptoms),
                    "processing_ms":        result["processing_ms"],
                }

            # ── HIGH_CONFIDENCE — safe to expose disease information ───────
            top = preds[0]
            result["status"]     = "HIGH_CONFIDENCE"
            result["disease"]    = top["disease"]
            result["confidence"] = top["confidence_pct"]

            result["all_predictions"] = [
                {
                    "rank":        p["rank"],
                    "disease":     p["disease"],
                    "confidence":  p["confidence_pct"],
                    "description": p.get("description", ""),
                    "precautions": p.get("precautions", []),
                }
                for p in preds
            ]
            result["model_info"] = prediction.get("model_info", {})

        except Exception as exc:
            logger.error("[SymptomExtractor] Pipeline error: %s", exc, exc_info=True)
            result["error"] = f"Prediction pipeline error: {exc}"

        result["processing_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result

    # -----------------------------------------------------------------------
    # BioBERT Utilities
    # -----------------------------------------------------------------------

    def _embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Compute mean-pooled BioBERT [CLS] embeddings for a list of strings.

        Parameters
        ----------
        texts : List[str]
        batch_size : int

        Returns
        -------
        np.ndarray  shape (len(texts), 768)
        """
        import torch

        all_embeddings: List[np.ndarray] = []
        tok = self._biobert_tok
        mdl = self._biobert_mdl
        dev = self._biobert_dev

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Replace underscores with spaces for tokeniser
            readable = [t.replace("_", " ") for t in batch]

            encoded = tok(
                readable,
                return_tensors   = "pt",
                padding          = True,
                truncation       = True,
                max_length       = 64,
            ).to(dev)

            with torch.no_grad():
                outputs = mdl(**encoded)

            # Mean pool over non-padding tokens
            token_embeddings = outputs.last_hidden_state       # (B, L, 768)
            attention_mask   = encoded["attention_mask"]       # (B, L)
            mask_expanded    = attention_mask.unsqueeze(-1).float()
            sum_embeddings   = (token_embeddings * mask_expanded).sum(dim=1)
            sum_mask         = mask_expanded.sum(dim=1).clamp(min=1e-9)
            mean_embeddings  = (sum_embeddings / sum_mask).cpu().numpy()  # (B, 768)

            all_embeddings.append(mean_embeddings)

        return np.vstack(all_embeddings)  # (N, 768)

    def _cosine_similarity(self, a: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between vector a (768,) and matrix B (N, 768).

        Returns
        -------
        np.ndarray  shape (N,)
        """
        a_norm = a / (np.linalg.norm(a) + 1e-9)
        B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
        return B_norm @ a_norm

    def _biobert_filter(
        self,
        candidates: List[str],
        biobert_text: str,
    ) -> List[str]:
        """
        Use BioBERT to score each candidate against the full sentence embedding
        and against the closest symptom embedding.

        A candidate is retained if either:
          (a) its cosine similarity to any known symptom vector ≥ threshold, OR
          (b) the candidate string itself directly fuzzy-matches (pre-screen).

        This step is a *filter*, not a matcher — unrecognised candidates are
        still passed to MedicalEntityMatcher for a second chance.

        Parameters
        ----------
        candidates : List[str]
        biobert_text : str  — lightly preprocessed input for BioBERT

        Returns
        -------
        List[str]  — filtered candidates
        """
        if not candidates or self._symptom_embeddings is None:
            return candidates

        try:
            # Embed all candidates at once
            cand_embeddings = self._embed_texts(candidates)   # (C, 768)

            filtered: List[str] = []
            for idx, (cand, cand_emb) in enumerate(zip(candidates, cand_embeddings)):
                sims = self._cosine_similarity(cand_emb, self._symptom_embeddings)
                max_sim = float(np.max(sims))
                if max_sim >= BIOBERT_SIMILARITY_THR:
                    filtered.append(cand)
                    logger.debug(
                        "  [BioBERT-keep] %-25s max_sim=%.3f", cand, max_sim
                    )
                else:
                    logger.debug(
                        "  [BioBERT-drop] %-25s max_sim=%.3f", cand, max_sim
                    )

            # Safety net: if filter removed everything, pass all candidates through
            return filtered if filtered else candidates

        except Exception as exc:
            logger.warning("[BioBERT filter] Failed (%s); using all candidates.", exc)
            return candidates

    # -----------------------------------------------------------------------
    # Candidate Generation
    # -----------------------------------------------------------------------

    def _generate_candidates(self, clean_text: str) -> List[str]:
        """
        Generate single-word tokens and multi-word n-gram phrases from text.

        Negated tokens (tagged by TextPreprocessor as NEG_*) are removed.
        Duplicate candidates are dropped.

        Parameters
        ----------
        clean_text : str  — output of TextPreprocessor.preprocess()

        Returns
        -------
        List[str]  — unique candidate strings in underscore_lower form
        """
        tokens = clean_text.split()
        seen: set[str] = set()
        candidates: List[str] = []

        def _add(phrase: str) -> None:
            canon = self._canonicalise(phrase)
            if canon and canon not in seen and len(canon) >= MIN_SYMPTOM_TOKEN_LEN:
                seen.add(canon)
                candidates.append(canon)

        # Single tokens
        for tok in tokens:
            if not tok.lower().startswith("neg_"):
                _add(tok)

        # N-gram phrases (2 to MAX_NGRAM_SIZE)
        clean_tokens = [t for t in tokens if not t.lower().startswith("neg_")]
        for n in range(2, min(MAX_NGRAM_SIZE + 1, len(clean_tokens) + 1)):
            for i in range(len(clean_tokens) - n + 1):
                phrase = "_".join(clean_tokens[i : i + n])
                _add(phrase)

        return candidates

    @staticmethod
    def _canonicalise(raw: str) -> str:
        """Lowercase, underscored canonical form."""
        if not isinstance(raw, str):
            return ""
        text = raw.strip().lower()
        text = re.sub(r"[\s\-]+", "_", text)
        text = re.sub(r"[^a-z0-9_]", "", text)
        text = re.sub(r"_+", "_", text).strip("_")
        return text


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _print_result(result: Dict[str, Any]) -> None:
    """Pretty-print the prediction result to stdout."""

    status = result.get("status")

    # ── LOW_CONFIDENCE response ───────────────────────────────────────
    # When confidence is below the 80 % threshold, display the LOW_CONFIDENCE
    # structured response only — never a disease name.
    if status == "LOW_CONFIDENCE":
        print("\n" + "=" * 65)
        print("  PREDICTION RESULT")
        print("=" * 65)
        low_conf_output = {
            "status":               result["status"],
            "message":              result["message"],
            "confidence":           result["confidence"],
            "recognized_symptoms":  result["recognized_symptoms"],
        }
        print(json.dumps(low_conf_output, indent=2, ensure_ascii=False))
        print("=" * 65 + "\n")
        return

    # ── Error response ──────────────────────────────────────────────
    if result.get("error"):
        print("\n" + "=" * 65)
        print("  PREDICTION RESULT")
        print("=" * 65)
        print(f"\n[WARNING] {result['error']}")
        print("=" * 65 + "\n")
        return

    # ── HIGH_CONFIDENCE response ─────────────────────────────────────
    # Only reached when confidence ≥ 80 % — safe to display disease details.
    compact = {
        "status":     result.get("status"),
        "disease":    result.get("disease"),
        "confidence": result.get("confidence"),
        "symptoms":   result.get("symptoms", []),
    }
    print("\n" + "=" * 65)
    print("  PREDICTION RESULT")
    print("=" * 65)
    print(json.dumps(compact, indent=2, ensure_ascii=False))

    print(f"\n  Processing time : {result.get('processing_ms', 'N/A')} ms")

    preds = result.get("all_predictions", [])
    if len(preds) > 1:
        print(f"\n  {'Rank':<5} {'Disease':<40} {'Confidence':>12}")
        print("  " + "-" * 58)
        for p in preds:
            print(
                f"  #{p['rank']:<4} {p['disease']:<40} "
                f"{p['confidence']:>10.2f}%"
            )

    top = preds[0] if preds else {}
    if top.get("description"):
        print(f"\n  Description : {top['description'][:120]}…")
    if top.get("precautions"):
        print(f"  Precautions : {', '.join(top['precautions'])}")

    mi = result.get("model_info", {})
    if mi:
        print(
            f"\n  Model : {mi.get('name', 'N/A')}  |  "
            f"CV Accuracy: {mi.get('best_cv_accuracy', 'N/A')}"
        )
    print("=" * 65 + "\n")


def main() -> None:
    """
    CLI entry point.

    Usage:
        python -m nlp.symptom_extractor
        python -m nlp.symptom_extractor "I have fever and headache"
        python -m nlp.symptom_extractor --no-biobert "fever, cough"
    """
    # Force UTF-8 output (Windows compatibility)
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(
        level   = logging.WARNING,   # suppress verbose init logs in CLI mode
        format  = "%(levelname)s | %(message)s",
    )

    # Parse args
    args = sys.argv[1:]
    use_biobert = True
    if "--no-biobert" in args:
        use_biobert = False
        args = [a for a in args if a != "--no-biobert"]

    print("\n" + "=" * 65)
    print("  AI Medical Chatbot — BioBERT Symptom Extractor (Module 3)")
    print("=" * 65)

    # Get input text
    if args:
        raw_input = " ".join(args)
    else:
        print("\n  Tip: You can also run:")
        print('  python -m nlp.symptom_extractor "I have fever and headache"')
        print('  python -m nlp.symptom_extractor --no-biobert "fever, cough"')
        print()
        try:
            raw_input = input("  Enter your symptoms: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[ABORT] No input received.")
            sys.exit(0)

    if not raw_input:
        print("[ERROR] No input provided.")
        sys.exit(1)

    print(f"\n  Input  : \"{raw_input}\"")
    print(f"  BioBERT: {'enabled' if use_biobert else 'disabled (--no-biobert)'}")
    print("\n  [Processing …]")

    # Run pipeline
    extractor = SymptomExtractor(use_biobert=use_biobert, top_n_diseases=5)
    result    = extractor.extract_and_predict(raw_input)

    _print_result(result)


if __name__ == "__main__":
    main()
