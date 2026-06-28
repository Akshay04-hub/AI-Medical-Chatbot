"""
services/__init__.py — Business Services Package
=================================================
This package decouples business logic from HTTP routing concerns.
Each service class handles one domain of the application.

    services/
    ├── __init__.py               ← This file
    ├── user_service.py           ← User CRUD operations
    ├── chat_history_service.py   ← Persist & retrieve conversation history
    ├── prediction_service.py     ← Orchestrates ML prediction pipeline
    └── report_service.py         ← Generates & stores health reports

Services depend on the database layer (repositories) and ML/NLP packages,
but never on Flask request/response objects — keeping them framework-agnostic.
"""
