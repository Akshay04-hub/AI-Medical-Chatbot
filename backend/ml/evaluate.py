"""
ml/evaluate.py — Model Evaluation & Reporting
===============================================
Responsible for:
  - Computing Accuracy, Precision (macro), Recall (macro), F1 (macro)
  - Generating a per-class classification report
  - Plotting and saving the confusion matrix as a PNG
  - Comparing multiple trained models on the same test set
  - Printing a styled summary table to stdout

Usage:
    from ml.evaluate import Evaluator
    ev = Evaluator(preprocessor)
    ev.evaluate(model, X_test, y_test)
    ev.compare_models({"RF": rf_model, "SVM": svm_model}, X_test, y_test)
"""

import os
import logging
import warnings
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE      = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "models"))


class Evaluator:
    """
    Evaluates a trained scikit-learn model on a held-out test set and
    produces a rich printed report plus a confusion-matrix PNG.

    Parameters
    ----------
    preprocessor : Preprocessor
        A fitted Preprocessor whose label_encoder is used to map numeric
        predictions back to human-readable disease names.
    models_dir : str
        Directory where confusion-matrix images are saved.
    """

    def __init__(self, preprocessor, models_dir: str = MODELS_DIR):
        self.preprocessor = preprocessor
        self.models_dir   = models_dir

    # ------------------------------------------------------------------
    # Single model evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: Optional[str] = None,
        save_confusion_matrix: bool = True,
    ) -> dict:
        """
        Evaluate *model* on (X_test, y_test) and print a full report.

        Returns
        -------
        dict with keys: accuracy, precision, recall, f1
        """
        if model_name is None:
            model_name = type(model).__name__

        logger.info("\nEvaluating: %s", model_name)

        y_pred = model.predict(X_test)
        class_names = list(self.preprocessor.label_encoder.classes_)

        # ── Scalar metrics ───────────────────────────────────────────
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_test, y_pred,    average="macro", zero_division=0)
        f1   = f1_score(y_test, y_pred,        average="macro", zero_division=0)

        metrics = {
            "accuracy":  round(acc,  4),
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
        }

        # ── Print summary ────────────────────────────────────────────
        self._print_metric_table(model_name, metrics)

        # ── Per-class classification report ─────────────────────────
        print("\n── Per-class Classification Report ──────────────────")
        print(
            classification_report(
                y_test, y_pred,
                target_names=class_names,
                zero_division=0,
            )
        )

        # ── Confusion matrix ─────────────────────────────────────────
        if save_confusion_matrix:
            cm_path = self._save_confusion_matrix(
                y_test, y_pred, class_names, model_name
            )
            logger.info("  Confusion matrix saved → %s", cm_path)

        return metrics

    # ------------------------------------------------------------------
    # Multi-model comparison
    # ------------------------------------------------------------------

    def compare_models(
        self,
        models: dict,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """
        Evaluate every model in *models* dict on the same test split and
        print a comparison table.

        Parameters
        ----------
        models : dict
            {model_name: fitted_estimator}

        Returns
        -------
        dict
            {model_name: metrics_dict}
        """
        all_results = {}
        for name, mdl in models.items():
            all_results[name] = self.evaluate(
                mdl, X_test, y_test,
                model_name=name,
                save_confusion_matrix=True,
            )

        self._print_comparison_table(all_results)
        return all_results

    # ------------------------------------------------------------------
    # Printing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _print_metric_table(model_name: str, metrics: dict):
        width = 50
        print("\n" + "=" * width)
        print(f"  Model : {model_name}")
        print("-" * width)
        print(f"  {'Accuracy':<15} {metrics['accuracy']:>8.4f}")
        print(f"  {'Precision':<15} {metrics['precision']:>8.4f}  (macro avg)")
        print(f"  {'Recall':<15} {metrics['recall']:>8.4f}  (macro avg)")
        print(f"  {'F1-Score':<15} {metrics['f1']:>8.4f}  (macro avg)")
        print("=" * width)

    @staticmethod
    def _print_comparison_table(results: dict):
        """Pretty-print multi-model comparison."""
        print("\n" + "=" * 70)
        print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>11} "
              f"{'Recall':>9} {'F1':>9}")
        print("-" * 70)

        sorted_models = sorted(
            results.items(), key=lambda kv: kv[1]["f1"], reverse=True
        )
        best_name = sorted_models[0][0]

        for name, m in sorted_models:
            marker = " ★" if name == best_name else "  "
            print(
                f"{name:<22} {m['accuracy']:>10.4f} {m['precision']:>11.4f} "
                f"{m['recall']:>9.4f} {m['f1']:>9.4f}{marker}"
            )
        print("=" * 70)

    # ------------------------------------------------------------------
    # Confusion matrix plotting
    # ------------------------------------------------------------------

    def _save_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: list,
        model_name: str,
    ) -> str:
        """
        Plot and save the confusion matrix as a PNG.

        For datasets with > 20 classes the per-cell annotations are disabled
        to keep the figure readable.
        """
        os.makedirs(self.models_dir, exist_ok=True)
        n_classes  = len(class_names)
        annotate   = n_classes <= 25
        fig_size   = max(12, n_classes // 2)

        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(fig_size, fig_size))
        sns.heatmap(
            cm,
            annot=annotate,
            fmt="d" if annotate else "",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            linewidths=0.4,
            linecolor="grey",
        )
        ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, pad=15)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label",      fontsize=11)
        plt.xticks(rotation=45, ha="right", fontsize=max(6, 9 - n_classes // 10))
        plt.yticks(rotation=0,             fontsize=max(6, 9 - n_classes // 10))
        plt.tight_layout()

        # Sanitise filename
        safe_name = model_name.replace(" ", "_").replace("/", "-")
        out_path  = os.path.join(self.models_dir, f"confusion_matrix_{safe_name}.png")
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return out_path


# ---------------------------------------------------------------------------
# Standalone usage / smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    project_root = os.path.normpath(os.path.join(_HERE, ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from ml.data_loader import DataLoader
    from ml.preprocess  import Preprocessor
    import joblib

    loader = DataLoader()
    main_df, severity_df, _, _ = loader.load_all()

    pre = Preprocessor()
    X_train, X_test, y_train, y_test = pre.fit_transform(main_df, severity_df)

    # Load saved best model
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    if not os.path.isfile(model_path):
        print("No saved model found.  Run train_model.py first.")
        sys.exit(1)

    model = joblib.load(model_path)
    ev    = Evaluator(pre)
    ev.evaluate(model, X_test, y_test)
