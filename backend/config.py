"""
config.py — Centralized Application Configuration
==================================================
Loads all environment variables from .env and exposes them
as strongly-typed Python attributes through a unified Config
hierarchy following the SOLID Open/Closed Principle.

Hierarchy:
    BaseConfig  →  DevelopmentConfig / ProductionConfig / TestingConfig

Usage:
    from config import get_config
    config = get_config()           # auto-selects based on FLASK_ENV
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env into os.environ before any attribute is read
# ---------------------------------------------------------------------------
load_dotenv()


# ===========================================================================
# Base Configuration (shared across all environments)
# ===========================================================================
class BaseConfig:
    """
    Base configuration class.
    All environment-specific configs inherit from this class.
    Follows the Open/Closed Principle — open for extension, closed for
    modification. Add new settings here; override them in subclasses.
    """

    # -----------------------------------------------------------------------
    # Flask Core
    # -----------------------------------------------------------------------
    SECRET_KEY: str = os.getenv("SECRET_KEY", "change-this-secret-key-in-production")
    DEBUG: bool = False
    TESTING: bool = False

    # -----------------------------------------------------------------------
    # Server
    # -----------------------------------------------------------------------
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 5000))

    # -----------------------------------------------------------------------
    # MongoDB
    # -----------------------------------------------------------------------
    MONGO_URI: str = os.getenv(
        "MONGO_URI", "mongodb://localhost:27017/medical_chatbot"
    )
    MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "medical_chatbot")

    # -----------------------------------------------------------------------
    # JWT (JSON Web Token)
    # -----------------------------------------------------------------------
    JWT_SECRET_KEY: str = os.getenv(
        "JWT_SECRET_KEY", "change-this-jwt-secret-in-production"
    )
    JWT_ACCESS_TOKEN_EXPIRES: timedelta = timedelta(
        seconds=int(os.getenv("JWT_ACCESS_TOKEN_EXPIRES", 3600))
    )
    JWT_REFRESH_TOKEN_EXPIRES: timedelta = timedelta(
        seconds=int(os.getenv("JWT_REFRESH_TOKEN_EXPIRES", 604800))
    )
    JWT_ALGORITHM: str = "HS256"

    # -----------------------------------------------------------------------
    # Security
    # -----------------------------------------------------------------------
    BCRYPT_LOG_ROUNDS: int = int(os.getenv("BCRYPT_LOG_ROUNDS", 12))

    # -----------------------------------------------------------------------
    # CORS (Cross-Origin Resource Sharing)
    # -----------------------------------------------------------------------
    CORS_ORIGINS: list = os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")

    # -----------------------------------------------------------------------
    # File Uploads
    # -----------------------------------------------------------------------
    UPLOAD_FOLDER: str = os.getenv("UPLOAD_FOLDER", "uploads/")
    MAX_CONTENT_LENGTH: int = int(
        os.getenv("MAX_CONTENT_LENGTH", 16 * 1024 * 1024)   # 16 MB
    )
    ALLOWED_EXTENSIONS: set = {"png", "jpg", "jpeg", "gif", "pdf", "txt", "csv"}

    # -----------------------------------------------------------------------
    # Logging
    # -----------------------------------------------------------------------
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "logs/app.log")

    # -----------------------------------------------------------------------
    # Dataset Paths
    # -----------------------------------------------------------------------
    DATASET_BASE_PATH: str = os.getenv("DATASET_BASE_PATH", "../dataset")
    DISEASE_PREDICTION_PATH: str = os.getenv(
        "DISEASE_PREDICTION_PATH", "../dataset/disease_prediction"
    )
    SYMPTOM2DISEASE_PATH: str = os.getenv(
        "SYMPTOM2DISEASE_PATH", "../dataset/symptom2Disease"
    )
    MEDICAL_QA_PATH: str = os.getenv("MEDICAL_QA_PATH", "../dataset/medical_qa")
    DRUG_REVIEW_PATH: str = os.getenv("DRUG_REVIEW_PATH", "../dataset/drug_review")

    # -----------------------------------------------------------------------
    # ML Model Paths (reserved for Module 2+)
    # -----------------------------------------------------------------------
    MODELS_BASE_PATH: str = os.getenv("MODELS_BASE_PATH", "../models")
    BIOBERT_MODEL_NAME: str = os.getenv(
        "BIOBERT_MODEL_NAME", "dmis-lab/biobert-base-cased-v1.1"
    )


# ===========================================================================
# Development Configuration
# ===========================================================================
class DevelopmentConfig(BaseConfig):
    """
    Development environment configuration.
    Enables debug mode and verbose logging.
    """
    DEBUG: bool = True
    LOG_LEVEL: str = "DEBUG"
    BCRYPT_LOG_ROUNDS: int = 4          # Faster hashing during development


# ===========================================================================
# Production Configuration
# ===========================================================================
class ProductionConfig(BaseConfig):
    """
    Production environment configuration.
    Disables debug mode and enforces stricter security settings.
    """
    DEBUG: bool = False
    LOG_LEVEL: str = "WARNING"


# ===========================================================================
# Testing Configuration
# ===========================================================================
class TestingConfig(BaseConfig):
    """
    Testing environment configuration.
    Uses an isolated test database and faster bcrypt rounds.
    """
    TESTING: bool = True
    DEBUG: bool = True
    MONGO_URI: str = "mongodb://localhost:27017/medical_chatbot_test"
    MONGO_DB_NAME: str = "medical_chatbot_test"
    BCRYPT_LOG_ROUNDS: int = 4
    JWT_ACCESS_TOKEN_EXPIRES: timedelta = timedelta(minutes=5)


# ===========================================================================
# Config Selector
# ===========================================================================
_CONFIG_MAP: dict = {
    "development": DevelopmentConfig,
    "production":  ProductionConfig,
    "testing":     TestingConfig,
}


def get_config() -> BaseConfig:
    """
    Return the configuration class that matches the FLASK_ENV variable.
    Defaults to DevelopmentConfig if FLASK_ENV is not set or unrecognized.

    Returns:
        BaseConfig: An instance of the appropriate config class.
    """
    env: str = os.getenv("FLASK_ENV", "development").lower()
    config_class = _CONFIG_MAP.get(env, DevelopmentConfig)
    return config_class()
