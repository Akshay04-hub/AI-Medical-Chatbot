"""
nlp/__init__.py — Natural Language Processing Package
======================================================
Module 3: BioBERT + NLP Symptom Extraction

Package structure
-----------------
nlp/
├── __init__.py               ← This file  (public re-exports)
├── biobert_loader.py         ← BioBERT Singleton (dmis-lab/biobert-base-cased-v1.1)
├── text_preprocessing.py     ← Normalisation pipeline (lowercase, abbrev, negation…)
├── medical_entity_matcher.py ← Fuzzy vocabulary matching against symptom_list.joblib
└── symptom_extractor.py      ← End-to-end pipeline + CLI demo

Quick-start
-----------
    from nlp.symptom_extractor import SymptomExtractor

    extractor = SymptomExtractor()
    result    = extractor.extract_and_predict("I have fever and headache")
    # result = {
    #     "disease":    "Fungal infection",
    #     "confidence": 98.7,
    #     "symptoms":   ["fever", "headache"],
    #     ...
    # }

CLI demo
--------
    python -m nlp.symptom_extractor
    python -m nlp.symptom_extractor "I have fever and headache"
    python -m nlp.symptom_extractor --no-biobert "fever, cough"
"""

from nlp.biobert_loader import (
    get_biobert,
    get_biobert_device,
    is_biobert_loaded,
)
from nlp.text_preprocessing import TextPreprocessor
from nlp.medical_entity_matcher import MedicalEntityMatcher
from nlp.symptom_extractor import SymptomExtractor

__all__ = [
    # BioBERT singleton accessors
    "get_biobert",
    "get_biobert_device",
    "is_biobert_loaded",
    # Sub-components (usable independently)
    "TextPreprocessor",
    "MedicalEntityMatcher",
    # Full pipeline
    "SymptomExtractor",
]
