"""
models/__init__.py — Data Models Package (Schemas / ODM)
=========================================================
This package defines the data structures (schemas) for MongoDB documents.
We use plain Python dataclasses / TypedDicts rather than a heavy ODM so
that the code stays lightweight and testable.

    models/
    ├── __init__.py         ← This file
    ├── user_model.py       ← User document schema
    ├── chat_model.py       ← Chat session & message document schema
    ├── prediction_model.py ← Disease prediction result document schema
    └── report_model.py     ← Health report document schema

Each model class provides:
    - to_dict()   : Converts to a plain dict for MongoDB insert.
    - from_dict() : Constructs an instance from a MongoDB document.
"""
