"""
ml/data_loader.py — Dataset Loader
====================================
Responsible for:
  - Locating and loading dataset.csv, Symptom-severity.csv,
    symptom_Description.csv, and symptom_precaution.csv
  - Returning clean DataFrames ready for preprocessing

Usage:
    from ml.data_loader import DataLoader
    loader = DataLoader()
    df, severity, descriptions, precautions = loader.load_all()
"""

import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Resolve the dataset directory relative to this file's location so the
# module works regardless of the current working directory.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.normpath(
    os.path.join(_HERE, "..", "..", "dataset", "disease_prediction")
)


class DataLoader:
    """Loads all CSVs in the disease-prediction dataset folder."""

    # ------------------------------------------------------------------
    # File names (relative to DATASET_DIR)
    # ------------------------------------------------------------------
    DATASET_FILE    = "dataset.csv"
    SEVERITY_FILE   = "Symptom-severity.csv"
    DESC_FILE       = "symptom_Description.csv"
    PRECAUTION_FILE = "symptom_precaution.csv"

    def __init__(self, dataset_dir: str = DATASET_DIR):
        self.dataset_dir = dataset_dir
        self._verify_dir()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def load_main_dataset(self) -> pd.DataFrame:
        """Load dataset.csv — rows are patients, columns are Disease + Symptom_1…17."""
        path = self._full_path(self.DATASET_FILE)
        logger.info("Loading main dataset from: %s", path)
        df = pd.read_csv(path)
        logger.info("  Shape: %s  |  Diseases: %d unique",
                    df.shape, df["Disease"].nunique())
        return df

    def load_severity(self) -> pd.DataFrame:
        """Load Symptom-severity.csv — symptom → severity weight mapping."""
        path = self._full_path(self.SEVERITY_FILE)
        logger.info("Loading severity weights from: %s", path)
        df = pd.read_csv(path)
        # Normalise column names
        df.columns = [c.strip().lower() for c in df.columns]
        df["symptom"] = df["symptom"].str.strip().str.lower()
        logger.info("  %d symptom severity entries loaded.", len(df))
        return df

    def load_descriptions(self) -> pd.DataFrame:
        """Load symptom_Description.csv — disease → textual description."""
        path = self._full_path(self.DESC_FILE)
        logger.info("Loading disease descriptions from: %s", path)
        df = pd.read_csv(path)
        logger.info("  %d disease descriptions loaded.", len(df))
        return df

    def load_precautions(self) -> pd.DataFrame:
        """Load symptom_precaution.csv — disease → up to 4 precaution actions."""
        path = self._full_path(self.PRECAUTION_FILE)
        logger.info("Loading precautions from: %s", path)
        df = pd.read_csv(path)
        logger.info("  %d precaution entries loaded.", len(df))
        return df

    def load_all(self):
        """
        Convenience method that loads every CSV file.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (main_df, severity_df, descriptions_df, precautions_df)
        """
        main_df       = self.load_main_dataset()
        severity_df   = self.load_severity()
        desc_df       = self.load_descriptions()
        precaution_df = self.load_precautions()
        return main_df, severity_df, desc_df, precaution_df

    # ------------------------------------------------------------------
    # Private utilities
    # ------------------------------------------------------------------

    def _full_path(self, filename: str) -> str:
        return os.path.join(self.dataset_dir, filename)

    def _verify_dir(self):
        if not os.path.isdir(self.dataset_dir):
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_dir}\n"
                "Make sure you are running from the project root or that "
                "DATASET_DIR is set correctly."
            )
        required = [self.DATASET_FILE, self.SEVERITY_FILE]
        for f in required:
            fp = self._full_path(f)
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"Required file missing: {fp}")
        logger.info("DataLoader initialised — dataset dir: %s", self.dataset_dir)


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s | %(message)s")
    loader = DataLoader()
    main, severity, desc, prec = loader.load_all()

    print("\n=== Main Dataset (first 3 rows) ===")
    print(main.head(3))
    print("\n=== Severity (first 5 rows) ===")
    print(severity.head(5))
    print("\n=== Descriptions (first 3 rows) ===")
    print(desc.head(3))
    print("\n=== Precautions (first 3 rows) ===")
    print(prec.head(3))
