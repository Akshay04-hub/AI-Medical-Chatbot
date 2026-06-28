"""
database/__init__.py — Database Package Initializer
====================================================
Exposes the MongoDBConnection singleton so other packages
can import it directly:

    from database import mongo_connection
"""

from .mongo_connection import MongoDBConnection

# Singleton instance reused across the entire application
mongo_connection = MongoDBConnection()

__all__ = ["MongoDBConnection", "mongo_connection"]
