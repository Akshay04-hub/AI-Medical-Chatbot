"""
api/__init__.py — API Blueprint Registry
=========================================
Registers all Flask Blueprints into the application factory.

This module is the central hub for mounting versioned API routes.
All blueprints are imported and registered here so that app.py
remains clean and Blueprint declarations are co-located.

Pattern used: Application Factory + Blueprint Registry

Usage (from app.py):
    from api import register_blueprints
    register_blueprints(app)

Registered blueprints:
    - api/health.py               → /api/v1/health/*   (Module 1)
    - api/prediction_routes.py    → /api/predict/*      (Module 4)
    - api/recommendation_routes.py→ /api/recommend/*    (Module 4)
"""

import logging
from flask import Flask

logger = logging.getLogger(__name__)


def register_blueprints(app: Flask) -> None:
    """
    Mount all API Blueprints onto the Flask application instance.

    Args:
        app (Flask): The application instance created by the factory.
    """
    # -----------------------------------------------------------------------
    # Health Check Blueprint (Module 1 — minimal skeleton)
    # -----------------------------------------------------------------------
    from api.health import health_bp
    app.register_blueprint(health_bp, url_prefix="/api/v1/health")
    logger.info("  ✓ Health blueprint registered at /api/v1/health")

    # -----------------------------------------------------------------------
    # Module 4 — Medical Prediction API + Recommendation Engine
    # -----------------------------------------------------------------------
    from api.prediction_routes import prediction_bp
    app.register_blueprint(prediction_bp, url_prefix="/api/predict")
    logger.info("  ✓ Prediction blueprint registered at /api/predict")

    from api.recommendation_routes import recommendation_bp
    app.register_blueprint(recommendation_bp, url_prefix="/api/recommend")
    logger.info("  ✓ Recommendation blueprint registered at /api/recommend")

    # -----------------------------------------------------------------------
    # Conversational Chat Blueprint — multi-round symptom collection
    # -----------------------------------------------------------------------
    from api.chat_routes import chat_bp
    app.register_blueprint(chat_bp, url_prefix="/api/predict/chat")
    logger.info("  ✓ Chat blueprint registered at /api/predict/chat")

    logger.info("✅ All API Blueprints registered.")
