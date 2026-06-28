"""
chatbot/conversation_manager.py — In-Memory Conversation Session Manager
=========================================================================
Manages multi-round symptom collection state per chat session.

Design
------
- Pure in-memory dict — no database, no Redis, no external dependency.
- Each session is identified by a client-supplied session_id (UUID string).
- Sessions are pruned after MAX_SESSION_AGE_SECONDS of inactivity to avoid
  unbounded memory growth.
- Thread-safe for single-worker Flask dev server usage.
  (For multi-worker production, replace _sessions with Redis.)

Session schema
--------------
{
    "session_id":           str,
    "accumulated_symptoms": list[str],   # grows & deduplicates across rounds
    "round_count":          int,         # 1-based; increments after each reply
    "status":               "in_progress" | "done",
    "last_active":          float,       # time.monotonic() timestamp
}

Constants
---------
MAX_ROUNDS          — after this many unsuccessful rounds, give up (default 7)
MAX_SESSION_AGE_SEC — prune sessions idle longer than this (default 1800 s)
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_ROUNDS          : int   = 7   # ML confidence always checked first; this is the last-resort fallback
MAX_SESSION_AGE_SEC : float = 1800.0   # 30 minutes


# ---------------------------------------------------------------------------
# ConversationManager
# ---------------------------------------------------------------------------

class ConversationManager:
    """
    Singleton-compatible in-memory store for chat sessions.

    Typical usage (inside a Flask route)
    -------------------------------------
    mgr     = ConversationManager()            # or use the module singleton
    session = mgr.get_or_create(session_id)

    mgr.add_symptoms(session_id, new_symptoms)
    mgr.increment_round(session_id)

    accumulated = mgr.get_accumulated_symptoms(session_id)
    round_num   = mgr.get_round(session_id)

    mgr.close(session_id)                      # marks as done, clears later
    """

    def __init__(self) -> None:
        # { session_id: session_dict }
        self._sessions: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self, session_id: str) -> dict:
        """
        Return the existing session for *session_id*, or create a fresh one.

        Also touches the ``last_active`` timestamp so the session is not
        pruned while the user is actively chatting.
        """
        self._prune_stale()

        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "session_id":           session_id,
                "accumulated_symptoms": [],
                "round_count":          0,
                "status":               "in_progress",
                "last_active":          time.monotonic(),
            }
            logger.debug("[ConvManager] New session created: %s", session_id)
        else:
            self._sessions[session_id]["last_active"] = time.monotonic()

        return self._sessions[session_id]

    def add_symptoms(self, session_id: str, new_symptoms: List[str]) -> List[str]:
        """
        Merge *new_symptoms* into the session's accumulated list.

        Deduplication is applied: symptoms already stored are not added again.
        Returns the updated accumulated symptom list.
        """
        session = self.get_or_create(session_id)
        existing = set(session["accumulated_symptoms"])

        added = []
        for sym in new_symptoms:
            sym_clean = sym.strip().lower()
            if sym_clean and sym_clean not in existing:
                session["accumulated_symptoms"].append(sym_clean)
                existing.add(sym_clean)
                added.append(sym_clean)

        if added:
            logger.debug(
                "[ConvManager] Session %s | added symptoms: %s | total: %s",
                session_id, added, session["accumulated_symptoms"],
            )
        return session["accumulated_symptoms"]

    def increment_round(self, session_id: str) -> int:
        """
        Increment the round counter and return the new value.
        Called after each LOW_CONFIDENCE reply to the user.
        """
        session = self.get_or_create(session_id)
        session["round_count"] += 1
        logger.debug(
            "[ConvManager] Session %s | round incremented to %d",
            session_id, session["round_count"],
        )
        return session["round_count"]

    def get_accumulated_symptoms(self, session_id: str) -> List[str]:
        """Return the accumulated symptom list for a session (read-only view)."""
        session = self._sessions.get(session_id)
        if session is None:
            return []
        return list(session["accumulated_symptoms"])

    def get_round(self, session_id: str) -> int:
        """Return the current round count (0 = no rounds completed yet)."""
        session = self._sessions.get(session_id)
        return session["round_count"] if session else 0

    def is_max_rounds(self, session_id: str) -> bool:
        """Return True if the session has exhausted all allowed rounds."""
        return self.get_round(session_id) >= MAX_ROUNDS

    def close(self, session_id: str) -> None:
        """
        Mark the session as done.
        The session is kept briefly so the client can read the final state,
        but will be pruned on the next request cycle.
        """
        if session_id in self._sessions:
            self._sessions[session_id]["status"] = "done"
            # Backdate last_active so it's pruned on the very next prune pass
            self._sessions[session_id]["last_active"] = 0.0
            logger.debug("[ConvManager] Session %s closed.", session_id)

    def exists(self, session_id: str) -> bool:
        """Return True if the session exists and is still in_progress."""
        s = self._sessions.get(session_id)
        return s is not None and s["status"] == "in_progress"

    def session_info(self, session_id: str) -> Optional[dict]:
        """Return a safe (non-mutating) copy of a session, or None."""
        s = self._sessions.get(session_id)
        if s is None:
            return None
        return {
            "session_id":           s["session_id"],
            "accumulated_symptoms": list(s["accumulated_symptoms"]),
            "round_count":          s["round_count"],
            "status":               s["status"],
        }

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def _prune_stale(self) -> None:
        """
        Remove sessions that have been idle for more than MAX_SESSION_AGE_SEC.
        This is called on every public method to keep memory bounded.
        """
        now   = time.monotonic()
        stale = [
            sid for sid, s in self._sessions.items()
            if (now - s["last_active"]) > MAX_SESSION_AGE_SEC
        ]
        for sid in stale:
            del self._sessions[sid]
            logger.debug("[ConvManager] Pruned stale session: %s", sid)

    def active_session_count(self) -> int:
        """Return the number of in-progress sessions (useful for monitoring)."""
        return sum(
            1 for s in self._sessions.values() if s["status"] == "in_progress"
        )


# ---------------------------------------------------------------------------
# Module-level singleton — imported by chat_routes.py
# ---------------------------------------------------------------------------
_conversation_manager = ConversationManager()


def get_conversation_manager() -> ConversationManager:
    """Return the process-level ConversationManager singleton."""
    return _conversation_manager
