"""
nlp/biobert_loader.py — BioBERT Singleton Loader
==================================================
Loads the BioBERT model and tokenizer ONCE and caches the instance for the
entire process lifetime (Singleton pattern via module-level state).

Model : dmis-lab/biobert-base-cased-v1.1  (HuggingFace Transformers)

Why a Singleton?
    Loading a 400 MB transformer every request would cripple performance.
    The _BioBERTLoader class is private; callers always use get_biobert().

Usage:
    from nlp.biobert_loader import get_biobert

    tokenizer, model = get_biobert()
    inputs   = tokenizer("fever and headache", return_tensors="pt")
    outputs  = model(**inputs)
    embeddings = outputs.last_hidden_state   # shape: (1, seq_len, 768)
"""

import logging
import os
import threading
from typing import Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BIOBERT_MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"

# Allow override via environment variable (useful in CI / air-gapped envs)
_MODEL_NAME = os.environ.get("BIOBERT_MODEL_NAME", BIOBERT_MODEL_NAME)


# ---------------------------------------------------------------------------
# Private Singleton Class
# ---------------------------------------------------------------------------

class _BioBERTLoader:
    """
    Thread-safe Singleton that holds the tokenizer and model after first load.

    Attributes
    ----------
    tokenizer : transformers.BertTokenizer
        Subword tokenizer from the BioBERT checkpoint.
    model : transformers.BertModel
        Encoder-only BERT model for biomedical text.
    is_loaded : bool
        True after the first successful load.
    """

    _instance = None
    _lock      = threading.Lock()

    def __new__(cls):
        # Double-checked locking — safe under Python's GIL
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialised = False
        return cls._instance

    def load(self) -> None:
        """Download (first time) or restore from cache and store references."""
        if self._initialised:
            return

        with self._lock:
            if self._initialised:   # double-check after acquiring lock
                return

            logger.info("[BioBERT] Loading tokenizer and model: %s", _MODEL_NAME)

            try:
                # Import here so the module can be imported without torch
                from transformers import BertTokenizer, BertModel
                import torch

                self.tokenizer = BertTokenizer.from_pretrained(_MODEL_NAME)
                self.model     = BertModel.from_pretrained(_MODEL_NAME)
                self.model.eval()   # inference-only: disable dropout

                # Move to GPU if available for speed
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.model  = self.model.to(self.device)

                self.is_loaded    = True
                self._initialised = True

                logger.info(
                    "[BioBERT] Model loaded successfully on device: %s", self.device
                )

            except ImportError as exc:
                raise ImportError(
                    "transformers and/or torch are not installed.\n"
                    "Run:  pip install transformers torch"
                ) from exc
            except Exception as exc:
                logger.error("[BioBERT] Failed to load model: %s", exc)
                raise

    # -----------------------------------------------------------------------
    # Properties (safe accessors)
    # -----------------------------------------------------------------------

    @property
    def tokenizer_instance(self):
        self._assert_loaded()
        return self.tokenizer

    @property
    def model_instance(self):
        self._assert_loaded()
        return self.model

    def _assert_loaded(self):
        if not self._initialised:
            raise RuntimeError(
                "BioBERT has not been loaded yet. "
                "Call get_biobert() before accessing the model."
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_biobert() -> Tuple:
    """
    Return the (tokenizer, model) tuple, loading BioBERT on the first call.

    This function is the *only* public entry-point for other modules.
    The model is loaded lazily on the first invocation and reused thereafter.

    Returns
    -------
    tokenizer : transformers.BertTokenizer
    model     : transformers.BertModel  (eval mode, on CPU/GPU)

    Example
    -------
    >>> tokenizer, model = get_biobert()
    >>> inputs  = tokenizer("I have fever", return_tensors="pt")
    >>> outputs = model(**inputs)
    >>> last_hidden = outputs.last_hidden_state   # (1, seq_len, 768)
    """
    loader = _BioBERTLoader()
    loader.load()
    return loader.tokenizer_instance, loader.model_instance


def get_biobert_device():
    """Return the torch device BioBERT is running on (cpu / cuda)."""
    loader = _BioBERTLoader()
    loader.load()
    return loader.device


def is_biobert_loaded() -> bool:
    """Non-loading check — True if the Singleton has already been initialised."""
    loader = _BioBERTLoader()
    return getattr(loader, "_initialised", False)


# ---------------------------------------------------------------------------
# Module-level smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("[TEST] Loading BioBERT via get_biobert() …")
    tok, mdl = get_biobert()
    print(f"[OK]   Tokenizer vocab size : {tok.vocab_size}")
    print(f"[OK]   Model hidden size    : {mdl.config.hidden_size}")
    print(f"[OK]   Device              : {get_biobert_device()}")

    # Quick forward pass
    import torch
    sample   = "Patient presents with fever, cough and chest pain."
    inputs   = tok(sample, return_tensors="pt").to(get_biobert_device())
    with torch.no_grad():
        outputs  = mdl(**inputs)
    print(f"[OK]   Embedding shape     : {outputs.last_hidden_state.shape}")

    # Confirm Singleton — second call must return same objects
    tok2, mdl2 = get_biobert()
    assert tok2 is tok and mdl2 is mdl, "Singleton violated!"
    print("[OK]   Singleton confirmed (same objects returned on second call).")
