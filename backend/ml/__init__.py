"""
ml/__init__.py — Machine Learning Package
==========================================
Module 2: Disease Prediction Model

Sub-modules
-----------
data_loader  : Load and return all dataset CSVs as DataFrames
preprocess   : Clean, encode, and split the raw dataset
train_model  : Train RF / SVM / XGBoost with 5-fold CV; save best model
evaluate     : Compute metrics, print reports, save confusion matrices
predict      : Lazy-loading inference engine (used by Flask API in Module 3)

Quickstart
----------
Training (run once from backend/ directory):
    python -m ml.train_model

Inference:
    from ml.predict import DiseasePredictor
    predictor = DiseasePredictor()
    result = predictor.predict(["fever", "cough", "headache"])
"""

from .predict import DiseasePredictor
from .preprocess import Preprocessor
from .data_loader import DataLoader

__all__ = [
    "DiseasePredictor",
    "Preprocessor",
    "DataLoader",
]
