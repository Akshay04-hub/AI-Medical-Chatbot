"""
database/mongo_connection.py — MongoDB Connection Manager
==========================================================
Implements a thread-safe Singleton pattern for managing the
PyMongo MongoClient lifecycle.

Responsibilities:
    - Establish the connection to MongoDB using URI from config.
    - Expose the target database object for all repositories.
    - Provide health-check and graceful disconnect utilities.
    - Ensure a single MongoClient instance is reused across requests
      (avoids connection-pool exhaustion).

Usage:
    from database import mongo_connection

    db   = mongo_connection.get_db()
    users_col = db["users"]
"""

import logging
import threading
from typing import Optional

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import (
    ConfigurationError,
    ConnectionFailure,
    ServerSelectionTimeoutError,
)

logger = logging.getLogger(__name__)


class MongoDBConnection:
    """
    Thread-safe Singleton wrapper around PyMongo MongoClient.

    Pattern: Singleton (double-checked locking)
    Principle: Single Responsibility — only handles DB lifecycle.
    """

    _instance: Optional["MongoDBConnection"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "MongoDBConnection":
        """Ensure only one instance is created even under concurrent access."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:              # double-checked locking
                    cls._instance = super().__new__(cls)
                    cls._instance._client: Optional[MongoClient] = None
                    cls._instance._db: Optional[Database] = None
        return cls._instance

    # -----------------------------------------------------------------------
    # Public Interface
    # -----------------------------------------------------------------------

    def connect(self, mongo_uri: str, db_name: str) -> None:
        """
        Initialize the MongoClient and verify connectivity.

        Args:
            mongo_uri (str): Full MongoDB connection URI from config.
            db_name   (str): Name of the database to use.

        Raises:
            ConnectionFailure: If the server is unreachable.
            ConfigurationError: If the URI is malformed.
        """
        if self._client is not None:
            logger.debug("MongoDB client already initialized — skipping reconnect.")
            return

        try:
            logger.info("Connecting to MongoDB at: %s", mongo_uri)
            self._client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,   # 5-second timeout for health check
                connectTimeoutMS=10000,
                maxPoolSize=50,                  # Connection pool upper bound
                retryWrites=True,
            )
            # Trigger an actual network call to verify the connection
            self._client.admin.command("ping")
            self._db = self._client[db_name]

            logger.info(
                "✅ MongoDB connected successfully. Database: '%s'", db_name
            )
        except ServerSelectionTimeoutError as exc:
            logger.critical("❌ MongoDB server not reachable: %s", exc)
            raise ConnectionFailure(f"MongoDB server not reachable: {exc}") from exc
        except ConfigurationError as exc:
            logger.critical("❌ MongoDB URI configuration error: %s", exc)
            raise

    def get_db(self) -> Database:
        """
        Return the active database handle.

        Returns:
            pymongo.database.Database

        Raises:
            RuntimeError: If connect() has not been called yet.
        """
        if self._db is None:
            raise RuntimeError(
                "MongoDB is not connected. Call mongo_connection.connect() first."
            )
        return self._db

    def get_collection(self, collection_name: str):
        """
        Convenience helper — returns a specific collection from the active DB.

        Args:
            collection_name (str): Name of the MongoDB collection.

        Returns:
            pymongo.collection.Collection
        """
        return self.get_db()[collection_name]

    def health_check(self) -> bool:
        """
        Ping the MongoDB server to verify liveness.

        Returns:
            bool: True if server is reachable, False otherwise.
        """
        try:
            if self._client is None:
                return False
            self._client.admin.command("ping")
            return True
        except Exception as exc:
            logger.warning("MongoDB health check failed: %s", exc)
            return False

    def disconnect(self) -> None:
        """
        Close the MongoClient and release connection pool resources.
        Call this on application shutdown.
        """
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            logger.info("MongoDB client disconnected.")
