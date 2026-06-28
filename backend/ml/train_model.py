"""
ml/train_model.py — Multi-Model Training Orchestrator
=======================================================
Responsible for:
  - Training Random Forest, SVM, and XGBoost (if installed)
  - Running 5-fold cross-validation on each model
  - Selecting the best model by mean CV accuracy
  - Saving the best model to backend/models/best_model.joblib
  - Saving a JSON metadata file with model identity and CV scores

Entry point:
    python -m ml.train_model          (run from backend/ directory)
    python backend/ml/train_model.py  (run from project root)
"""

import os
import sys
import json
import time
import logging
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
import joblib

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "models"))

BEST_MODEL_FILE    = "best_model.joblib"
MODEL_METADATA_FILE = "model_metadata.json"

# ---------------------------------------------------------------------------
# Optional XGBoost
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not installed — skipping XGBoost training. "
                   "Install with: pip install xgboost")


# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

def _build_model_catalogue(n_classes: int) -> dict:
    """
    Return a dict of {name: sklearn-estimator} for every model to be trained.

    Parameters
    ----------
    n_classes : int
        Number of target classes (needed for XGBoost num_class).
    """
    catalogue = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,          # grow full trees — RF handles overfit well
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced", # handles any mild class imbalance
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            decision_function_shape="ovr",
            probability=True,        # enables predict_proba for confidence scores
            random_state=42,
        ),
    }

    if XGBOOST_AVAILABLE:
        catalogue["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            objective="multi:softprob",
            num_class=n_classes,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

    return catalogue


# ---------------------------------------------------------------------------
# Core trainer
# ---------------------------------------------------------------------------

class ModelTrainer:
    """
    Orchestrates cross-validation training across all models and selects
    the best performer.

    Parameters
    ----------
    cv_folds : int
        Number of stratified cross-validation folds (default 5).
    scoring : str
        sklearn scoring metric used for CV ranking (default "accuracy").
    models_dir : str
        Directory where trained artefacts are persisted.
    """

    def __init__(
        self,
        cv_folds: int = 5,
        scoring: str = "accuracy",
        models_dir: str = MODELS_DIR,
    ):
        self.cv_folds   = cv_folds
        self.scoring    = scoring
        self.models_dir = models_dir

        self.cv_results_: dict = {}          # {model_name: cv_scores_array}
        self.best_model_name_: str = ""
        self.best_model_ = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "ModelTrainer":
        """
        Cross-validate and then fully train every model in the catalogue.

        1. Run StratifiedKFold CV on each model.
        2. Select winner by mean CV score.
        3. Re-train winner on the *entire* training split.
        4. Save the winner to disk.
        """
        n_classes = len(np.unique(y_train))
        catalogue  = _build_model_catalogue(n_classes)

        logger.info("=" * 60)
        logger.info("Starting training - %d models, %d-fold CV",
                    len(catalogue), self.cv_folds)
        logger.info("Training samples: %d | Classes: %d", len(y_train), n_classes)
        logger.info("=" * 60)

        cv_splitter = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=42
        )

        summary_rows = []

        for name, model in catalogue.items():
            logger.info("\n[%s] Running %d-fold cross-validation...", name, self.cv_folds)
            t0 = time.perf_counter()

            scores = cross_val_score(
                model, X_train, y_train,
                cv=cv_splitter,
                scoring=self.scoring,
                n_jobs=-1,
            )
            elapsed = time.perf_counter() - t0

            self.cv_results_[name] = scores
            mean_score = scores.mean()
            std_score  = scores.std()

            logger.info(
                "  CV %s: %.4f +/- %.4f  (folds: %s)  [%.1fs]",
                self.scoring.upper(), mean_score, std_score,
                " ".join(f"{s:.3f}" for s in scores),
                elapsed,
            )
            summary_rows.append({
                "model": name,
                "mean_cv": round(float(mean_score), 6),
                "std_cv":  round(float(std_score),  6),
                "folds":   scores.tolist(),
                "elapsed_s": round(elapsed, 2),
            })

        # ------------------------------------------------------------------
        # Select best model
        # ------------------------------------------------------------------
        self.best_model_name_ = max(
            self.cv_results_, key=lambda k: self.cv_results_[k].mean()
        )
        best_scores = self.cv_results_[self.best_model_name_]
        logger.info(
            "\n[BEST] Best model: %s  (mean CV %s = %.4f)",
            self.best_model_name_,
            self.scoring.upper(),
            best_scores.mean(),
        )

        # ------------------------------------------------------------------
        # Retrain winner on the full training set
        # ------------------------------------------------------------------
        logger.info("Re-training %s on full training data...", self.best_model_name_)
        self.best_model_ = catalogue[self.best_model_name_]
        t0 = time.perf_counter()
        self.best_model_.fit(X_train, y_train)
        logger.info("  Done in %.2fs.", time.perf_counter() - t0)

        # ------------------------------------------------------------------
        # Save artefacts
        # ------------------------------------------------------------------
        self._save(summary_rows)

        return self

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self, summary_rows: list):
        os.makedirs(self.models_dir, exist_ok=True)

        # Best model
        model_path = os.path.join(self.models_dir, BEST_MODEL_FILE)
        joblib.dump(self.best_model_, model_path)
        logger.info("  Saved best model -> %s", model_path)

        # Metadata JSON
        best_scores = self.cv_results_[self.best_model_name_]
        metadata = {
            "best_model": self.best_model_name_,
            "cv_folds":   self.cv_folds,
            "scoring":    self.scoring,
            "best_mean_cv": round(float(best_scores.mean()), 6),
            "best_std_cv":  round(float(best_scores.std()),  6),
            "all_models":   summary_rows,
        }
        meta_path = os.path.join(self.models_dir, MODEL_METADATA_FILE)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info("  Saved metadata     -> %s", meta_path)

    def load_best_model(self):
        """Load the persisted best model from disk."""
        model_path = os.path.join(self.models_dir, BEST_MODEL_FILE)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"No saved model found at: {model_path}")
        self.best_model_ = joblib.load(model_path)
        logger.info("Best model loaded from %s", model_path)
        return self.best_model_

    def print_cv_summary(self):
        """Pretty-print a CV comparison table to stdout."""
        if not self.cv_results_:
            print("No CV results yet - run .fit() first.")
            return

        print("\n" + "=" * 55)
        print(f"{'Model':<20} {'Mean CV':>10} {'Std CV':>10} {'Best?':>7}")
        print("-" * 55)
        for name, scores in sorted(
            self.cv_results_.items(), key=lambda kv: kv[1].mean(), reverse=True
        ):
            marker = "[*]" if name == self.best_model_name_ else "   "
            print(
                f"{name:<20} {scores.mean():>10.4f} {scores.std():>10.4f} {marker:>7}"
            )
        print("=" * 55)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import io
    # Force UTF-8 output on Windows to avoid cp1252 codec errors
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Add project root to sys.path so relative imports work
    project_root = os.path.normpath(os.path.join(_HERE, ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from ml.data_loader import DataLoader
    from ml.preprocess  import Preprocessor

    # ── Load data ──────────────────────────────────────────────────────
    logger.info("Loading dataset...")
    loader = DataLoader()
    main_df, severity_df, _, _ = loader.load_all()

    # -- Preprocess ----------------------------------------------------
    logger.info("Preprocessing...")
    pre = Preprocessor(test_size=0.20, random_state=42, use_severity_weights=False)
    X_train, X_test, y_train, y_test = pre.fit_transform(main_df, severity_df)
    pre.save()

    # ── Train ──────────────────────────────────────────────────────────
    trainer = ModelTrainer(cv_folds=5, scoring="accuracy")
    trainer.fit(X_train, y_train)
    trainer.print_cv_summary()

    # -- Evaluate on held-out test set ---------------------------------
    logger.info("\nRunning test-set evaluation...")
    from ml.evaluate import Evaluator
    evaluator = Evaluator(pre)
    evaluator.evaluate(trainer.best_model_, X_test, y_test)

    logger.info("\nAll done. Artefacts saved to: %s", MODELS_DIR)


if __name__ == "__main__":
    main()
