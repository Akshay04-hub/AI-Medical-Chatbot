"""
utils/logger.py — Centralized Application Logger
=================================================
Configures the root Python logger with:
    - A colored console handler (for development visibility).
    - A rotating file handler (for persistent production logs).
    - A structured format including timestamp, level, module, and message.

Usage:
    from utils.logger import setup_logging

    # Call once at application startup (inside create_app)
    setup_logging(log_level="DEBUG", log_file="logs/app.log")

    # Then in any module:
    import logging
    logger = logging.getLogger(__name__)
    logger.info("Server started.")
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

# Try to use colorlog for prettier console output; fall back gracefully
try:
    import colorlog
    _COLORLOG_AVAILABLE = True
except ImportError:
    _COLORLOG_AVAILABLE = False


# ---------------------------------------------------------------------------
# Log Format Constants
# ---------------------------------------------------------------------------
_LOG_FORMAT_PLAIN = (
    "[%(asctime)s] %(levelname)-8s | %(name)-30s | %(message)s"
)
_LOG_FORMAT_COLOR = (
    "%(log_color)s[%(asctime)s] %(levelname)-8s%(reset)s | "
    "%(cyan)s%(name)-30s%(reset)s | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Maximum log file size before rotation (10 MB)
_MAX_BYTES = 10 * 1024 * 1024
# Number of rotated backup files to keep
_BACKUP_COUNT = 5


def setup_logging(log_level: str = "INFO", log_file: str = "logs/app.log") -> None:
    """
    Configure the root logger with console and file handlers.

    Args:
        log_level (str): Logging level string — DEBUG | INFO | WARNING | ERROR | CRITICAL.
        log_file  (str): Relative or absolute path to the log file.
    """
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Avoid adding duplicate handlers if setup_logging is called more than once
    if root_logger.handlers:
        root_logger.handlers.clear()

    # -----------------------------------------------------------------------
    # Console Handler
    # -----------------------------------------------------------------------
    if _COLORLOG_AVAILABLE:
        console_formatter = colorlog.ColoredFormatter(
            fmt=_LOG_FORMAT_COLOR,
            datefmt=_DATE_FORMAT,
            log_colors={
                "DEBUG":    "white",
                "INFO":     "green",
                "WARNING":  "yellow",
                "ERROR":    "red",
                "CRITICAL": "bold_red",
            },
        )
    else:
        console_formatter = logging.Formatter(
            fmt=_LOG_FORMAT_PLAIN, datefmt=_DATE_FORMAT
        )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # -----------------------------------------------------------------------
    # Rotating File Handler
    # -----------------------------------------------------------------------
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    file_formatter = logging.Formatter(fmt=_LOG_FORMAT_PLAIN, datefmt=_DATE_FORMAT)
    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)

    # -----------------------------------------------------------------------
    # Silence noisy third-party loggers in production
    # -----------------------------------------------------------------------
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("pymongo").setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "Logging initialized — level=%s, file=%s", log_level, log_file
    )
