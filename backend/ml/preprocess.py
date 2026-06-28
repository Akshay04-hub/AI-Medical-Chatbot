"""
ml/preprocess.py — Symptom Preprocessing & Feature Engineering
================================================================
Responsible for:
  - Cleaning raw symptom strings (strip whitespace, lowercase, normalise)
  - Building a multi-hot binary feature matrix (one column per unique symptom)
  - Encoding the Disease label column with LabelEncoder
  - Applying optional severity weighting to the feature matrix
  - Splitting into stratified train / test sets
  - Persisting/loading the fitted encoder and symptom list via joblib

Usage:
    from ml.preprocess import Preprocessor
    pre = Preprocessor()
    X_train, X_test, y_train, y_test = pre.fit_transform(raw_df, severity_df)
    pre.save()                          # writes to backend/models/
"""

import os
import logging
import re
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "models"))


class Preprocessor:
    """
    Transforms the raw disease dataset into numeric matrices for ML training.

    Parameters
    ----------
    test_size : float
        Fraction of data reserved for testing (default 0.20).
    random_state : int
        Seed for reproducibility.
    use_severity_weights : bool
        If True, multiply each binary symptom feature by its severity weight
        instead of using plain 0/1 values.
    models_dir : str
        Directory where encoder artefacts are saved / loaded.
    """

    ENCODER_FILE     = "label_encoder.joblib"
    SYMPTOM_LIST_FILE = "symptom_list.joblib"

    # Symptom columns in dataset.csv
    SYMPTOM_COLS = [f"Symptom_{i}" for i in range(1, 18)]

    def __init__(
        self,
        test_size: float = 0.20,
        random_state: int = 42,
        use_severity_weights: bool = False,
        models_dir: str = MODELS_DIR,
    ):
        self.test_size            = test_size
        self.random_state         = random_state
        self.use_severity_weights = use_severity_weights
        self.models_dir           = models_dir

        self.label_encoder: LabelEncoder = LabelEncoder()
        self.all_symptoms: list[str]     = []
        self.severity_map: dict          = {}
        self._is_fitted: bool            = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        raw_df: pd.DataFrame,
        severity_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: clean → encode → split.

        Parameters
        ----------
        raw_df : pd.DataFrame
            Output of DataLoader.load_main_dataset().
        severity_df : pd.DataFrame | None
            Output of DataLoader.load_severity(). Required when
            use_severity_weights=True.

        Returns
        -------
        X_train, X_test, y_train, y_test
        """
        logger.info("Starting preprocessing pipeline …")

        # 1. Build severity lookup
        if severity_df is not None:
            self.severity_map = self._build_severity_map(severity_df)
            logger.info("  Severity map built: %d entries", len(self.severity_map))

        # 2. Clean disease labels
        raw_df = raw_df.copy()
        raw_df["Disease"] = raw_df["Disease"].str.strip()

        # 3. Build master symptom vocabulary
        symptom_series = self._extract_all_symptoms(raw_df)
        self.all_symptoms = sorted(symptom_series)
        logger.info("  Unique symptoms discovered: %d", len(self.all_symptoms))

        # 4. Build feature matrix
        X = self._build_feature_matrix(raw_df)

        # 5. Encode labels
        y_raw = raw_df["Disease"].values
        y = self.label_encoder.fit_transform(y_raw)
        logger.info(
            "  Label encoder fitted: %d classes", len(self.label_encoder.classes_)
        )

        # 6. Stratified train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        logger.info(
            "  Train samples: %d | Test samples: %d", len(y_train), len(y_test)
        )

        self._is_fitted = True
        return X_train, X_test, y_train, y_test

    def transform(self, raw_df: pd.DataFrame) -> np.ndarray:
        """
        Apply the *already fitted* pipeline to new data (no label encoding).
        Used at inference time.
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor is not fitted. Call fit_transform() first "
                               "or load a saved preprocessor with .load().")
        return self._build_feature_matrix(raw_df)

    def encode_symptom_list(self, symptoms: list[str]) -> np.ndarray:
        """
        Convert a plain list of symptom strings into the feature vector
        expected by the trained model.  Suitable for Flask API inference.

        Parameters
        ----------
        symptoms : list[str]
            e.g. ["fever", "cough", "headache"]

        Returns
        -------
        np.ndarray  shape (1, n_symptoms)
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor not fitted.")

        cleaned = [self._clean_symptom(s) for s in symptoms]
        vector  = np.zeros((1, len(self.all_symptoms)), dtype=np.float32)

        for sym in cleaned:
            if sym in self.all_symptoms:
                idx = self.all_symptoms.index(sym)
                weight = self.severity_map.get(sym, 1) if self.use_severity_weights else 1
                vector[0, idx] = weight
            else:
                logger.warning("  Unknown symptom at inference: '%s' — ignored.", sym)

        return vector

    def decode_label(self, encoded_label: int) -> str:
        """Convert numeric prediction back to disease name."""
        return self.label_encoder.inverse_transform([encoded_label])[0]

    def decode_labels(self, encoded_labels: np.ndarray) -> np.ndarray:
        """Vectorised version of decode_label."""
        return self.label_encoder.inverse_transform(encoded_labels)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        """Save LabelEncoder + symptom vocabulary to models_dir."""
        os.makedirs(self.models_dir, exist_ok=True)
        enc_path = os.path.join(self.models_dir, self.ENCODER_FILE)
        sym_path = os.path.join(self.models_dir, self.SYMPTOM_LIST_FILE)

        joblib.dump(self.label_encoder, enc_path)
        joblib.dump(self.all_symptoms,  sym_path)
        logger.info("  Saved label encoder -> %s", enc_path)
        logger.info("  Saved symptom list  -> %s", sym_path)

    def load(self):
        """Load previously saved LabelEncoder + symptom vocabulary."""
        enc_path = os.path.join(self.models_dir, self.ENCODER_FILE)
        sym_path = os.path.join(self.models_dir, self.SYMPTOM_LIST_FILE)

        for p in (enc_path, sym_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Preprocessor artefact missing: {p}")

        self.label_encoder = joblib.load(enc_path)
        self.all_symptoms  = joblib.load(sym_path)
        self._is_fitted    = True
        logger.info("  Preprocessor loaded from %s", self.models_dir)
        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _clean_symptom(self, raw: str) -> str:
        """Lowercase, strip whitespace, normalise underscores / spaces."""
        if not isinstance(raw, str):
            return ""
        cleaned = raw.strip().lower()
        # Replace spaces and hyphens with underscores
        cleaned = re.sub(r"[\s\-]+", "_", cleaned)
        # Remove non-alphanumeric characters except underscores
        cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
        # Collapse multiple underscores
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        return cleaned

    def _extract_all_symptoms(self, df: pd.DataFrame) -> set:
        """Return the set of all unique, cleaned symptom tokens."""
        symptoms = set()
        for col in self.SYMPTOM_COLS:
            if col not in df.columns:
                continue
            for val in df[col].dropna():
                cleaned = self._clean_symptom(str(val))
                if cleaned:
                    symptoms.add(cleaned)
        return symptoms

    def _build_severity_map(self, severity_df: pd.DataFrame) -> dict:
        """Build {symptom_cleaned: weight} from the severity DataFrame."""
        smap = {}
        for _, row in severity_df.iterrows():
            sym = self._clean_symptom(str(row.get("symptom", "")))
            try:
                smap[sym] = float(row.get("weight", 1))
            except (ValueError, TypeError):
                smap[sym] = 1.0
        return smap

    def _build_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """
        Construct a (n_samples × n_symptoms) binary (or weighted) matrix.
        """
        n_rows = len(df)
        n_cols = len(self.all_symptoms)
        sym_index = {s: i for i, s in enumerate(self.all_symptoms)}

        X = np.zeros((n_rows, n_cols), dtype=np.float32)

        for row_idx, row in enumerate(df[self.SYMPTOM_COLS].itertuples(index=False)):
            for cell in row:
                cleaned = self._clean_symptom(str(cell)) if cell is not None else ""
                if not cleaned:
                    continue
                col_idx = sym_index.get(cleaned)
                if col_idx is not None:
                    weight = (
                        self.severity_map.get(cleaned, 1)
                        if self.use_severity_weights
                        else 1.0
                    )
                    X[row_idx, col_idx] = weight

        return X


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from ml.data_loader import DataLoader

    loader = DataLoader()
    main_df, severity_df, _, _ = loader.load_all()

    pre = Preprocessor(use_severity_weights=False)
    X_train, X_test, y_train, y_test = pre.fit_transform(main_df, severity_df)

    print(f"\nX_train shape : {X_train.shape}")
    print(f"X_test  shape : {X_test.shape}")
    print(f"y_train unique: {len(set(y_train))} classes")
    print(f"Symptom vocab : {pre.all_symptoms[:5]} …")
    print(f"Classes sample: {list(pre.label_encoder.classes_[:5])}")
