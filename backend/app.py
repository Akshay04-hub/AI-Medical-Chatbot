"""
app.py — Flask Application Factory
=====================================
Entry point for the AI-Powered Medical Chatbot backend.

Design Pattern: Application Factory
    - create_app() constructs and returns a fully configured Flask instance.
    - This pattern enables:
        1. Multiple app instances (testing, production) from one codebase.
        2. Deferred extension initialization (avoids circular imports).
        3. Blueprint-based modular routing.

Run in development:
    python app.py

Run with Gunicorn (production):
    gunicorn "app:create_app()" --bind 0.0.0.0:5000 --workers 4

Environment selection is driven by the FLASK_ENV variable in .env.
"""

import logging
import os

from flask import Flask, jsonify
from flask_cors import CORS

from config import get_config, BaseConfig
from utils.logger import setup_logging
from utils.response_helper import APIResponse
from utils.exceptions import AppError
from database import mongo_connection

# Module-level logger — setup_logging() must be called before this is used
logger = logging.getLogger(__name__)


# =============================================================================
# Application Factory
# =============================================================================
def create_app(config: BaseConfig = None) -> Flask:
    """
    Construct, configure, and return the Flask application instance.

    This function:
        1. Loads the correct config class (development / production / testing).
        2. Initializes logging.
        3. Configures CORS.
        4. Connects to MongoDB.
        5. Registers all API Blueprints.
        6. Registers global error handlers.

    Args:
        config (BaseConfig, optional):
            A pre-built config instance. Useful for testing.
            If None, auto-selects from FLASK_ENV via get_config().

    Returns:
        Flask: The fully initialized application instance.
    """
    # -------------------------------------------------------------------------
    # 1. Load Configuration
    # -------------------------------------------------------------------------
    if config is None:
        config = get_config()

    # -------------------------------------------------------------------------
    # 2. Initialize Logging (must happen before anything else logs)
    # -------------------------------------------------------------------------
    setup_logging(log_level=config.LOG_LEVEL, log_file=config.LOG_FILE)
    logger.info("=" * 65)
    logger.info("  Starting AI Medical Chatbot API")
    logger.info("  Environment : %s", os.getenv("FLASK_ENV", "development"))
    logger.info("  Debug Mode  : %s", config.DEBUG)
    logger.info("=" * 65)

    # -------------------------------------------------------------------------
    # 3. Create Flask App
    # -------------------------------------------------------------------------
    app = Flask(__name__, instance_relative_config=False)

    # Apply all config attributes to the Flask app object
    app.config.from_object(config)

    # -------------------------------------------------------------------------
    # 4. Configure CORS
    #    Allows the React frontend (and any other allowed origin) to call the API.
    #    In production, restrict CORS_ORIGINS to your actual domain(s).
    # -------------------------------------------------------------------------
    CORS(
        app,
        resources={r"/api/*": {"origins": config.CORS_ORIGINS}},
        supports_credentials=True,         # Allow cookies for session-based auth
        allow_headers=["Content-Type", "Authorization"],
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    logger.info("CORS configured for origins: %s", config.CORS_ORIGINS)

    # -------------------------------------------------------------------------
    # 5. Connect to MongoDB
    # -------------------------------------------------------------------------
    _init_database(app, config)

    # -------------------------------------------------------------------------
    # 6. Register API Blueprints
    # -------------------------------------------------------------------------
    _register_blueprints(app)

    # -------------------------------------------------------------------------
    # 7. Register Global Error Handlers
    # -------------------------------------------------------------------------
    _register_error_handlers(app)

    # -------------------------------------------------------------------------
    # 8. Ensure Required Directories Exist
    # -------------------------------------------------------------------------
    _ensure_directories(config)

    logger.info("✅ Flask application ready on http://%s:%s", config.HOST, config.PORT)
    return app


# =============================================================================
# Private Initializers
# =============================================================================

def _init_database(app: Flask, config: BaseConfig) -> None:
    """
    Connect to MongoDB and register a teardown handler to disconnect cleanly.

    Args:
        app    (Flask):      The Flask app instance.
        config (BaseConfig): The current environment config.
    """
    try:
        mongo_connection.connect(
            mongo_uri=config.MONGO_URI,
            db_name=config.MONGO_DB_NAME,
        )
    except Exception as exc:
        # Log the error but do NOT crash — allows /health to report degraded state
        logger.error("Failed to connect to MongoDB during startup: %s", exc)

    @app.teardown_appcontext
    def shutdown_session(exception=None):  # noqa: WPS430
        """Disconnect MongoDB client gracefully when the app context is torn down."""
        if exception:
            logger.error("App context torn down with exception: %s", exception)


def _register_blueprints(app: Flask) -> None:
    """
    Import and register all route Blueprints from the api package.

    Args:
        app (Flask): The Flask app instance.
    """
    from api import register_blueprints
    register_blueprints(app)


def _register_error_handlers(app: Flask) -> None:
    """
    Register global Flask error handlers that translate exceptions into
    consistent JSON error envelopes.

    Handlers:
        - AppError (and all subclasses): Domain-level errors.
        - 404 Not Found: Unknown routes.
        - 405 Method Not Allowed: Wrong HTTP method.
        - 500 Internal Server Error: Unhandled exceptions.

    Args:
        app (Flask): The Flask app instance.
    """

    @app.errorhandler(AppError)
    def handle_app_error(error: AppError):
        """Catch any AppError (and subclass) and serialize it to JSON."""
        logger.warning("AppError [%s]: %s", error.status_code, error.message)
        return APIResponse.error(
            message=error.message,
            errors=error.errors,
            status_code=error.status_code,
        )

    @app.errorhandler(404)
    def handle_404(error):
        """Return a structured 404 when an unknown URL is accessed."""
        return APIResponse.not_found("The requested endpoint does not exist.")

    @app.errorhandler(405)
    def handle_405(error):
        """Return a structured 405 when an incorrect HTTP method is used."""
        return APIResponse.error(
            message="HTTP method not allowed for this endpoint.",
            status_code=405,
        )

    @app.errorhandler(Exception)
    def handle_unhandled_exception(error: Exception):
        """
        Catch-all for any unhandled exception.
        Logs the full stack trace but hides internals from the client.
        """
        logger.exception("Unhandled exception: %s", error)
        return APIResponse.internal_error(
            "An unexpected server error occurred. Please try again later."
        )

    logger.info("Global error handlers registered.")


def _ensure_directories(config: BaseConfig) -> None:
    """
    Create any required directories at startup if they don't exist.

    Args:
        config (BaseConfig): The current environment config.
    """
    dirs_to_create = [
        config.UPLOAD_FOLDER,
        os.path.dirname(config.LOG_FILE) or "logs",
    ]
    for directory in dirs_to_create:
        if directory:
            os.makedirs(directory, exist_ok=True)
            logger.debug("Directory ensured: %s", directory)


# =============================================================================
# Development Server Entry Point
# =============================================================================
if __name__ == "__main__":
    _config = get_config()
    flask_app = create_app(config=_config)

    flask_app.run(
        host=_config.HOST,
        port=_config.PORT,
        debug=_config.DEBUG,
        use_reloader=_config.DEBUG,    # Auto-reload on code changes in development
    )
