"""
ml/predict.py — Inference Engine
==================================
Responsible for:
  - Loading the best saved model + preprocessor artefacts at startup
  - Exposing a clean predict() API for use by Flask routes (Module 3)
  - Handling unknown symptoms gracefully
  - Returning top-N disease predictions with confidence percentages
  - Attaching supplementary metadata (description, precautions, severity)

Usage (programmatic):
    from ml.predict import DiseasePredictor
    predictor = DiseasePredictor()
    result = predictor.predict(["fever", "cough", "headache"])
    print(result)

Usage (CLI quick test):
    python -m ml.predict "fever,cough,headache"
    python backend/ml/predict.py "itching,skin_rash,chills"
"""

import os
import sys
import json
import logging
from typing import Optional

import numpy as np
import joblib

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE      = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "models"))

BEST_MODEL_FILE     = "best_model.joblib"
MODEL_METADATA_FILE = "model_metadata.json"

# ---------------------------------------------------------------------------
# Confidence Threshold
# ---------------------------------------------------------------------------
# Only predictions whose top-1 probability meets or exceeds this threshold
# are considered reliable enough to show a disease name to the user.
# Below this level the pipeline must NOT display a disease name and should
# instead prompt the user to supply additional symptoms.
# The ML model itself is NOT modified — this gate lives purely in the
# prediction pipeline (requirement: keep best_model.joblib unchanged).
CONFIDENCE_THRESHOLD = 80.0   # percent  (0–100 scale)


class DiseasePredictor:
    """
    Lazy-loading inference engine that wraps the best-trained model,
    the fitted Preprocessor, and optional metadata DataFrames.

    Parameters
    ----------
    models_dir : str
        Directory that contains best_model.joblib, label_encoder.joblib,
        symptom_list.joblib, and optionally model_metadata.json.
    top_n : int
        Number of disease predictions to return (ranked by confidence).
    """

    def __init__(self, models_dir: str = MODELS_DIR, top_n: int = 5):
        self.models_dir = models_dir
        self.top_n      = top_n

        self._model         = None
        self._preprocessor  = None
        self._descriptions  = {}    # {disease_name: description_text}
        self._precautions   = {}    # {disease_name: [p1, p2, p3, p4]}
        self._severity_map  = {}    # {symptom: weight}
        self._metadata      = {}    # content of model_metadata.json
        self._loaded        = False

    # ------------------------------------------------------------------
    # Lazy loader
    # ------------------------------------------------------------------

    def _ensure_loaded(self):
        """Load all artefacts on first call (avoids slow import-time I/O)."""
        if self._loaded:
            return

        # ── Preprocessor artefacts ────────────────────────────────────
        project_root = os.path.normpath(os.path.join(_HERE, ".."))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from ml.preprocess import Preprocessor

        self._preprocessor = Preprocessor(models_dir=self.models_dir)
        self._preprocessor.load()   # loads label_encoder + symptom_list

        # ── Best model ────────────────────────────────────────────────
        model_path = os.path.join(self.models_dir, BEST_MODEL_FILE)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"No trained model found at '{model_path}'.\n"
                "Please run `python -m ml.train_model` from the backend/ directory first."
            )
        self._model = joblib.load(model_path)
        logger.info("DiseasePredictor: model loaded from %s", model_path)

        # ── Optional metadata JSON ────────────────────────────────────
        meta_path = os.path.join(self.models_dir, MODEL_METADATA_FILE)
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

        # ── Load supplementary CSVs (descriptions, precautions) ───────
        self._load_supplementary_data()

        self._loaded = True

    def _load_supplementary_data(self):
        """Load disease descriptions and precautions from the dataset folder."""
        try:
            from ml.data_loader import DataLoader
            loader = DataLoader()
            _, severity_df, desc_df, prec_df = loader.load_all()

            # Descriptions  →  {disease: text}
            for _, row in desc_df.iterrows():
                key  = str(row.get("Disease", "")).strip()
                desc = str(row.get("Description", "")).strip()
                if key:
                    self._descriptions[key.lower()] = desc

            # Precautions  →  {disease: [p1, p2, p3, p4]}
            prec_cols = [c for c in prec_df.columns if c.lower().startswith("precaution")]
            for _, row in prec_df.iterrows():
                key  = str(row.get("Disease", "")).strip()
                plist = [str(row[c]).strip() for c in prec_cols
                         if isinstance(row[c], str) and row[c].strip()
                         and row[c].strip().lower() != "nan"]
                if key:
                    self._precautions[key.lower()] = plist

            # Severity weights (for response enrichment)
            self._severity_map = self._preprocessor.severity_map

        except Exception as exc:
            logger.warning("Could not load supplementary data: %s", exc)

    # ------------------------------------------------------------------
    # Core predict
    # ------------------------------------------------------------------

    def predict(self, symptoms: list[str]) -> dict:
        """
        Predict disease from a list of symptom strings.

        Parameters
        ----------
        symptoms : list[str]
            e.g. ["fever", "cough", "headache"]
            Accepts natural language variants; normalisation is handled
            internally by the Preprocessor.

        Returns
        -------
        dict with structure:
        {
            "input_symptoms": [...],          # original + cleaned
            "recognised_symptoms": [...],     # symptoms found in vocabulary
            "unknown_symptoms": [...],        # symptoms NOT in vocabulary
            "predictions": [                  # top-N results
                {
                  "rank": 1,
                  "disease": "Common Cold",
                  "confidence_pct": 87.3,
                  "description": "...",
                  "precautions": ["rest", "drink fluids", ...]
                },
                ...
            ],
            "model_info": {
                "name": "RandomForest",
                "best_cv_accuracy": 0.9821
            },
            # ── Confidence gate fields (added by threshold logic) ──────
            # 'confidence_status' is either "HIGH_CONFIDENCE" or "LOW_CONFIDENCE".
            # 'low_confidence' is True when the top-1 confidence_pct < CONFIDENCE_THRESHOLD.
            # Callers MUST check this flag before displaying a disease name.
            "confidence_status": "HIGH_CONFIDENCE" | "LOW_CONFIDENCE",
            "low_confidence": False | True,
        }
        """
        self._ensure_loaded()

        if not symptoms:
            raise ValueError("Symptom list cannot be empty.")

        # ── Validate / split recognised vs unknown symptoms ───────────
        vocab     = set(self._preprocessor.all_symptoms)
        pre       = self._preprocessor

        cleaned_inputs = [pre._clean_symptom(s) for s in symptoms]
        recognised  = [s for s in cleaned_inputs if s in vocab]
        unknown     = [s for s in cleaned_inputs if s not in vocab]

        if not recognised:
            return {
                "input_symptoms":      symptoms,
                "recognised_symptoms": [],
                "unknown_symptoms":    cleaned_inputs,
                "predictions":         [],
                "error": (
                    "None of the provided symptoms were recognised. "
                    "Please check spelling or use standard medical symptom terms."
                ),
            }

        # ── Build feature vector ──────────────────────────────────────
        X = pre.encode_symptom_list(recognised)

        # ── Predict probabilities ─────────────────────────────────────
        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(X)[0]
        else:
            # Fallback for models without predict_proba
            raw_pred = self._model.predict(X)[0]
            proba = np.zeros(len(pre.label_encoder.classes_))
            proba[raw_pred] = 1.0

        # ── Rank top-N predictions ────────────────────────────────────
        top_indices = np.argsort(proba)[::-1][: self.top_n]
        class_names = pre.label_encoder.classes_

        predictions = []
        for rank, idx in enumerate(top_indices, start=1):
            disease      = class_names[idx]
            confidence   = round(float(proba[idx]) * 100, 2)
            disease_key  = disease.lower()

            predictions.append({
                "rank":           rank,
                "disease":        disease,
                "confidence_pct": confidence,
                "description":    self._descriptions.get(disease_key, ""),
                "precautions":    self._precautions.get(disease_key, []),
            })

        # ── Build model info ──────────────────────────────────────────
        model_info = {
            "name":             self._metadata.get("best_model", type(self._model).__name__),
            "best_cv_accuracy": self._metadata.get("best_mean_cv", None),
        }

        # ── Confidence threshold gate ─────────────────────────────────
        # Evaluate whether the top-1 prediction clears the 80 % threshold.
        # This check lives entirely in the prediction pipeline and does NOT
        # alter the trained model or its probability outputs.
        top1_confidence = predictions[0]["confidence_pct"] if predictions else 0.0
        low_confidence  = top1_confidence < CONFIDENCE_THRESHOLD
        confidence_status = "LOW_CONFIDENCE" if low_confidence else "HIGH_CONFIDENCE"

        if low_confidence:
            logger.info(
                "DiseasePredictor: top-1 confidence %.2f%% is below threshold %.0f%%. "
                "Flagging as LOW_CONFIDENCE.",
                top1_confidence,
                CONFIDENCE_THRESHOLD,
            )

        return {
            "input_symptoms":      symptoms,
            "recognised_symptoms": recognised,
            "unknown_symptoms":    unknown,
            "predictions":         predictions,
            "model_info":          model_info,
            # Confidence gate — callers must check these before showing a disease name
            "confidence_status":   confidence_status,
            "low_confidence":      low_confidence,
        }

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def predict_top1(self, symptoms: list[str]) -> Optional[str]:
        """Return only the top disease name (or None on failure)."""
        result = self.predict(symptoms)
        preds  = result.get("predictions", [])
        return preds[0]["disease"] if preds else None

    def get_symptom_vocabulary(self) -> list[str]:
        """Return the full sorted symptom vocabulary."""
        self._ensure_loaded()
        return list(self._preprocessor.all_symptoms)

    def get_model_info(self) -> dict:
        """Return metadata about the loaded model."""
        self._ensure_loaded()
        return {
            "model_type":       type(self._model).__name__,
            "num_symptoms":     len(self._preprocessor.all_symptoms),
            "num_diseases":     len(self._preprocessor.label_encoder.classes_),
            "metadata":         self._metadata,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    project_root = os.path.normpath(os.path.join(_HERE, ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    if len(sys.argv) < 2:
        print("Usage: python -m ml.predict \"symptom1,symptom2,symptom3\"")
        print('Example: python -m ml.predict "fever,cough,headache"')
        sys.exit(1)

    raw_input  = sys.argv[1]
    symptoms   = [s.strip() for s in raw_input.split(",") if s.strip()]

    print(f"\n[PREDICT] Predicting for symptoms: {symptoms}\n")

    predictor = DiseasePredictor(top_n=5)
    result    = predictor.predict(symptoms)

    print(f"[OK] Recognised symptoms : {result['recognised_symptoms']}")
    if result.get("unknown_symptoms"):
        print(f"[WARN] Unknown symptoms   : {result['unknown_symptoms']}")

    if result.get("error"):
        print(f"\n[ERROR] {result['error']}")
        sys.exit(1)

    print(f"\n{'Rank':<5} {'Disease':<45} {'Confidence':>12}")
    print("-" * 65)
    for pred in result["predictions"]:
        print(f"#{pred['rank']:<4} {pred['disease']:<45} {pred['confidence_pct']:>10.2f}%")

    print("\n-- Top prediction details ----------------------------------------")
    top = result["predictions"][0]
    print(f"  Disease     : {top['disease']}")
    print(f"  Confidence  : {top['confidence_pct']}%")
    if top["description"]:
        print(f"  Description : {top['description'][:120]}...")
    if top["precautions"]:
        print(f"  Precautions : {', '.join(top['precautions'])}")

    mi = result["model_info"]
    print(f"\n  Model used  : {mi['name']}  |  CV accuracy: {mi.get('best_cv_accuracy', 'N/A')}")


if __name__ == "__main__":
    main()
