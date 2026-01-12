"""Session state for tracking pending content requests and content context.

Stores pending content requests (clarification needed) for multi-turn flows.
Also stores last successful content context (subject, class, lesson) to enable
context-aware follow-up requests like "thuc hanh" after viewing SCORM.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# TTL for pending requests (5 minutes)
PENDING_REQUEST_TTL_SECONDS = 300

# TTL for content context (10 minutes - longer since it's useful for follow-ups)
CONTENT_CONTEXT_TTL_SECONDS = 600


@dataclass
class ContentContext:
    """Stores last successful content context for a session.

    Used to provide context for follow-up requests like:
    - User views SCORM for ttnt lop 1 bai 1
    - User says "thuc hanh" -> should understand: practice for ttnt lop 1 bai 1
    """

    subject: Optional[str] = None
    class_num: Optional[int] = None
    lesson_num: Optional[int] = None
    last_intent: Optional[str] = None  # theory, practice, scorm
    created_at: float = field(default_factory=time.time)

    def is_expired(self) -> bool:
        """Check if this context has expired."""
        return (time.time() - self.created_at) > CONTENT_CONTEXT_TTL_SECONDS

    def has_context(self) -> bool:
        """Check if any meaningful context is stored."""
        return bool(self.subject or self.class_num or self.lesson_num)


@dataclass
class PendingContentRequest:
    """Represents a pending content request awaiting user clarification."""

    tool_name: str  # fetch_book_pdf, fetch_practice_data, fetch_scorm_data
    original_query: str  # Original user query
    missing_param: str  # What's missing: subject, class_num, lesson_num
    partial_params: Dict[str, Any] = field(default_factory=dict)  # Extracted params so far
    created_at: float = field(default_factory=time.time)

    def is_expired(self) -> bool:
        """Check if this pending request has expired."""
        return (time.time() - self.created_at) > PENDING_REQUEST_TTL_SECONDS


class SessionStateStore:
    """In-memory store for session state.

    Tracks pending content requests and content context per session.
    Thread-safe for async use.
    """

    def __init__(self):
        self._pending_requests: Dict[str, PendingContentRequest] = {}
        self._content_contexts: Dict[str, ContentContext] = {}

    def set_pending_request(
        self,
        session_id: str,
        tool_name: str,
        original_query: str,
        missing_param: str,
        partial_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a pending content request for a session.

        Args:
            session_id: Session ID
            tool_name: MCP tool name (fetch_book_pdf, etc.)
            original_query: Original user query
            missing_param: What parameter is missing (subject, etc.)
            partial_params: Parameters already extracted
        """
        self._pending_requests[session_id] = PendingContentRequest(
            tool_name=tool_name,
            original_query=original_query,
            missing_param=missing_param,
            partial_params=partial_params or {},
        )
        logger.info(
            f"Pending content request stored for session {session_id}: "
            f"tool={tool_name}, missing={missing_param}"
        )

    def get_pending_request(self, session_id: str) -> Optional[PendingContentRequest]:
        """Get pending content request for a session.

        Returns None if no pending request or if expired.

        Args:
            session_id: Session ID

        Returns:
            PendingContentRequest or None
        """
        pending = self._pending_requests.get(session_id)
        if pending:
            if pending.is_expired():
                logger.debug(f"Pending request for session {session_id} expired")
                self.clear_pending_request(session_id)
                return None
            return pending
        return None

    def has_pending_request(self, session_id: str) -> bool:
        """Check if session has a pending content request.

        Args:
            session_id: Session ID

        Returns:
            True if pending request exists and not expired
        """
        return self.get_pending_request(session_id) is not None

    def clear_pending_request(self, session_id: str) -> None:
        """Clear pending request for a session.

        Args:
            session_id: Session ID
        """
        if session_id in self._pending_requests:
            del self._pending_requests[session_id]
            logger.debug(f"Pending request cleared for session {session_id}")

    def cleanup_expired(self) -> int:
        """Remove all expired pending requests and content contexts.

        Returns:
            Number of items cleaned up
        """
        # Cleanup expired pending requests
        expired_requests = [
            sid for sid, req in self._pending_requests.items()
            if req.is_expired()
        ]
        for sid in expired_requests:
            del self._pending_requests[sid]

        # Cleanup expired content contexts
        expired_contexts = [
            sid for sid, ctx in self._content_contexts.items()
            if ctx.is_expired()
        ]
        for sid in expired_contexts:
            del self._content_contexts[sid]

        total_cleaned = len(expired_requests) + len(expired_contexts)
        if total_cleaned:
            logger.info(
                f"Cleaned up {len(expired_requests)} expired pending requests, "
                f"{len(expired_contexts)} expired content contexts"
            )

        return total_cleaned

    # ============================================
    # Content Context Methods
    # ============================================

    def set_content_context(
        self,
        session_id: str,
        subject: Optional[str] = None,
        class_num: Optional[int] = None,
        lesson_num: Optional[int] = None,
        intent: Optional[str] = None,
    ) -> None:
        """Store content context for a session after successful content retrieval.

        Args:
            session_id: Session ID
            subject: Subject code (ttnt, vhnt, etc.)
            class_num: Class number (1-12)
            lesson_num: Lesson number
            intent: Content intent (theory, practice, scorm)
        """
        # Get existing context and merge (don't overwrite with None)
        existing = self._content_contexts.get(session_id)
        if existing and not existing.is_expired():
            # Merge: only update non-None values
            new_subject = subject if subject else existing.subject
            new_class = class_num if class_num else existing.class_num
            new_lesson = lesson_num if lesson_num else existing.lesson_num
            new_intent = intent if intent else existing.last_intent
        else:
            new_subject = subject
            new_class = class_num
            new_lesson = lesson_num
            new_intent = intent

        self._content_contexts[session_id] = ContentContext(
            subject=new_subject,
            class_num=new_class,
            lesson_num=new_lesson,
            last_intent=new_intent,
        )
        logger.info(
            f"Content context stored for session {session_id}: "
            f"subject={new_subject}, class={new_class}, lesson={new_lesson}, intent={new_intent}"
        )

    def get_content_context(self, session_id: str) -> Optional[ContentContext]:
        """Get content context for a session.

        Returns None if no context or if expired.

        Args:
            session_id: Session ID

        Returns:
            ContentContext or None
        """
        ctx = self._content_contexts.get(session_id)
        if ctx:
            if ctx.is_expired():
                logger.debug(f"Content context for session {session_id} expired")
                self.clear_content_context(session_id)
                return None
            return ctx
        return None

    def has_content_context(self, session_id: str) -> bool:
        """Check if session has content context.

        Args:
            session_id: Session ID

        Returns:
            True if content context exists and not expired
        """
        ctx = self.get_content_context(session_id)
        return ctx is not None and ctx.has_context()

    def clear_content_context(self, session_id: str) -> None:
        """Clear content context for a session.

        Args:
            session_id: Session ID
        """
        if session_id in self._content_contexts:
            del self._content_contexts[session_id]
            logger.debug(f"Content context cleared for session {session_id}")


# Global singleton instance
_session_state_store: Optional[SessionStateStore] = None


def get_session_state_store() -> SessionStateStore:
    """Get global session state store singleton."""
    global _session_state_store
    if _session_state_store is None:
        _session_state_store = SessionStateStore()
    return _session_state_store
