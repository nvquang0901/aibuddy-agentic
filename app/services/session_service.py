"""
Session Service - Manages chat sessions with Redis persistence.

Provides a high-level interface for managing chat conversation history
with automatic session lifecycle management.
"""

import logging
from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass
from datetime import datetime

import structlog

from ..config.redis_config import get_redis_config
from ..config.performance_config import get_performance_config
from ..redis import RedisPoolManager

# Import from agent-commons (migrated from agent-core)
try:
    from agent_commons import (
        RedisChatStore,
        RedisChatStoreConfig,
    )
    AGENT_COMMONS_AVAILABLE = True
except ImportError:
    AGENT_COMMONS_AVAILABLE = False

logger = structlog.get_logger(__name__)


def _ensure_tool_pairs(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ensure tool responses have their corresponding tool_calls.

    OpenAI requires that messages with role='tool' must follow a message
    with 'tool_calls'. This function removes orphaned tool responses.

    Args:
        messages: List of message dicts

    Returns:
        Filtered list with valid tool pairs only
    """
    if not messages:
        return messages

    # Build set of valid tool_call_ids from assistant messages with tool_calls
    valid_tool_call_ids = set()
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                else:
                    tc_id = getattr(tc, "id", None)
                if tc_id:
                    valid_tool_call_ids.add(tc_id)

    # Filter messages - keep tool messages only if they have valid tool_call_id
    result = []
    removed_count = 0

    for msg in messages:
        if msg.get("role") == "tool":
            tool_call_id = msg.get("tool_call_id")
            if tool_call_id not in valid_tool_call_ids:
                removed_count += 1
                continue
        result.append(msg)

    if removed_count > 0:
        logger.warning(
            "session_service_removed_orphaned_tools",
            removed_count=removed_count,
        )

    return result


@dataclass
class SessionInfo:
    """Information about a chat session."""
    session_id: str
    user_id: Optional[str]
    subject: Optional[str]
    message_count: int
    created_at: Optional[str]
    last_message_at: Optional[str]
    metadata: Dict[str, Any]


class SessionService:
    """
    High-level service for managing chat sessions.

    Provides:
    - Session creation and retrieval
    - Message history management
    - Session metadata handling
    - Automatic cleanup

    Usage:
        service = SessionService()
        await service.initialize()

        # Add messages
        await service.add_message("session123", "user", "Hello!")
        await service.add_message("session123", "assistant", "Hi!")

        # Get history
        history = await service.get_history("session123")

        # Get session info
        info = await service.get_session_info("session123")
    """

    def __init__(
        self,
        history_ttl: int = 86400,  # 24 hours
        max_messages: int = 100,
    ):
        """
        Initialize Session Service.

        Args:
            history_ttl: Session TTL in seconds (default: 24 hours)
            max_messages: Maximum messages per session
        """
        self._history_ttl = history_ttl
        self._max_messages = max_messages
        self._store: Optional[RedisChatStore] = None
        self._initialized = False
        self._available = False

    async def initialize(self) -> bool:
        """
        Initialize the service and connect to Redis.

        Returns:
            True if Redis is available
        """
        if self._initialized:
            return self._available

        if not AGENT_COMMONS_AVAILABLE:
            logger.warning("agent_commons not available, session service disabled")
            self._initialized = True
            self._available = False
            return False

        try:
            # Get Redis config
            redis_config = get_redis_config()
            perf_config = get_performance_config()

            logger.info(
                "session_service_connecting",
                redis_host=redis_config.host,
                redis_port=redis_config.port,
                redis_db=redis_config.db,
                history_ttl=self._history_ttl,
                max_messages=self._max_messages,
                using_shared_pool=perf_config.feature_redis_pool_enabled,
            )

            # Create store config
            store_config = RedisChatStoreConfig(
                url=redis_config.url,
                host=redis_config.host,
                port=redis_config.port,
                password=redis_config.password,
                db=redis_config.db,
                history_ttl=self._history_ttl,
                max_messages=self._max_messages,
                use_shared_pool=perf_config.feature_redis_pool_enabled,
            )

            # Create and connect store (Task 1.3.4)
            # Use shared pool client when feature flag enabled
            if perf_config.feature_redis_pool_enabled:
                shared_client = await RedisPoolManager.get_client()
                self._store = RedisChatStore(store_config, redis_client=shared_client)
                logger.info("session_service_using_shared_pool")
            else:
                self._store = RedisChatStore(store_config)
            connected = await self._store.connect()

            self._available = connected
            self._initialized = True

            if connected:
                logger.info(
                    "session_service_connected",
                    redis_url=store_config.get_url().replace(redis_config.password or "", "***") if redis_config.password else store_config.get_url(),
                )
            else:
                logger.warning("session_service_redis_unavailable")

            return connected

        except Exception as e:
            logger.error(
                "session_service_init_failed",
                error=str(e),
                error_type=type(e).__name__,
            )
            self._initialized = True
            self._available = False
            return False

    async def _ensure_initialized(self):
        """Ensure service is initialized."""
        if not self._initialized:
            await self.initialize()

    @property
    def is_available(self) -> bool:
        """Check if service is available."""
        return self._available

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        user_id: Optional[str] = None,
        subject: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Add a message to session history.

        Optimized to use RedisChatStore's pipelined add_message which handles:
        - Message storage
        - Token counting
        - Metadata updates
        - TTL refresh

        All in just 2 Redis round-trips (read + write pipelines).

        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content
            user_id: Optional user ID (stored in metadata)
            subject: Optional subject (stored in metadata)
            metadata: Additional metadata

        Returns:
            True if successful
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            logger.warning(
                "session_service_add_message_unavailable",
                session_id=session_id,
                role=role,
            )
            return False

        try:
            logger.debug(
                "session_service_adding_message",
                session_id=session_id,
                role=role,
                content_length=len(content),
            )

            # Build metadata
            msg_metadata = metadata or {}
            if user_id:
                msg_metadata["user_id"] = user_id
            if subject:
                msg_metadata["subject"] = subject

            # Add message - RedisChatStore.add_message now handles:
            # - Message storage with pipeline
            # - Metadata updates (including user_id, subject if in msg_metadata)
            # - TTL refresh
            # All in 2 Redis round-trips instead of 8+
            success = await self._store.add_message(
                session_id=session_id,
                role=role,
                content=content,
                metadata=msg_metadata,
            )

            # NOTE: Removed redundant operations that are now handled by pipelined add_message:
            # - get_session_metadata + set_session_metadata (metadata updated in pipeline)
            # - extend_session_ttl (TTL refreshed in pipeline)

            logger.info(
                "session_service_message_added",
                session_id=session_id,
                role=role,
                success=success,
            )

            return success

        except Exception as e:
            logger.error(
                "session_service_add_message_failed",
                session_id=session_id,
                role=role,
                error=str(e),
                error_type=type(e).__name__,
            )
            return False

    async def get_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Get conversation history for a session.

        Args:
            session_id: Session identifier
            limit: Maximum messages to return

        Returns:
            List of message dicts with 'role' and 'content'
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            logger.warning(
                "session_service_get_history_unavailable",
                session_id=session_id,
            )
            return []

        try:
            logger.debug(
                "session_service_getting_history",
                session_id=session_id,
                limit=limit,
            )

            messages = await self._store.get_history(
                session_id=session_id,
                limit=limit or self._max_messages,
            )

            # Filter orphaned tool messages to prevent OpenAI API errors
            messages = _ensure_tool_pairs(messages)

            logger.info(
                "session_service_history_retrieved",
                session_id=session_id,
                message_count=len(messages),
            )

            return messages

        except Exception as e:
            logger.error(
                "session_service_get_history_failed",
                session_id=session_id,
                error=str(e),
                error_type=type(e).__name__,
            )
            return []

    async def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        """
        Get session information.

        Args:
            session_id: Session identifier

        Returns:
            SessionInfo or None if not found
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            return None

        try:
            # Check if session exists
            if not await self._store.session_exists(session_id):
                return None

            # Get metadata and count
            metadata = await self._store.get_session_metadata(session_id) or {}
            message_count = await self._store.get_message_count(session_id)

            return SessionInfo(
                session_id=session_id,
                user_id=metadata.get("user_id"),
                subject=metadata.get("subject"),
                message_count=message_count,
                created_at=metadata.get("created_at"),
                last_message_at=metadata.get("last_message_at"),
                metadata=metadata,
            )

        except Exception as e:
            logger.error(f"Failed to get session info: {e}")
            return None

    async def session_exists(self, session_id: str) -> bool:
        """
        Check if a session exists.

        Args:
            session_id: Session identifier

        Returns:
            True if session exists
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            return False

        try:
            return await self._store.session_exists(session_id)
        except Exception:
            return False

    async def clear_session(self, session_id: str) -> bool:
        """
        Clear all messages in a session.

        Args:
            session_id: Session identifier

        Returns:
            True if successful
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            return False

        try:
            return await self._store.clear_session(session_id)
        except Exception as e:
            logger.error(f"Failed to clear session: {e}")
            return False

    async def extend_session(
        self,
        session_id: str,
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Extend session TTL.

        Args:
            session_id: Session identifier
            ttl: New TTL in seconds

        Returns:
            True if successful
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            return False

        try:
            return await self._store.extend_session_ttl(session_id, ttl)
        except Exception:
            return False

    async def get_active_sessions(
        self,
        user_id: Optional[str] = None,
    ) -> List[str]:
        """
        Get list of active session IDs.

        Args:
            user_id: Optional filter by user ID

        Returns:
            List of session IDs
        """
        await self._ensure_initialized()

        if not self._available or not self._store:
            return []

        try:
            sessions = await self._store.get_active_sessions()

            # Filter by user_id if specified
            if user_id:
                filtered = []
                for session_id in sessions:
                    info = await self.get_session_info(session_id)
                    if info and info.user_id == user_id:
                        filtered.append(session_id)
                return filtered

            return sessions

        except Exception as e:
            logger.error(f"Failed to get active sessions: {e}")
            return []

    async def get_or_create_session(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> SessionInfo:
        """
        Get existing session or create new one.

        Args:
            session_id: Session identifier
            user_id: User ID for new session
            subject: Subject for new session

        Returns:
            SessionInfo
        """
        await self._ensure_initialized()

        # Try to get existing
        info = await self.get_session_info(session_id)
        if info:
            return info

        # Create new session by setting metadata
        if self._available and self._store:
            await self._store.set_session_metadata(session_id, {
                "user_id": user_id,
                "subject": subject,
                "created_at": datetime.now().isoformat(),
            })

        return SessionInfo(
            session_id=session_id,
            user_id=user_id,
            subject=subject,
            message_count=0,
            created_at=datetime.now().isoformat(),
            last_message_at=None,
            metadata={},
        )


# Global instance
_session_service: Optional[SessionService] = None


async def get_session_service() -> SessionService:
    """
    Get or create global SessionService instance.

    Returns:
        SessionService instance
    """
    global _session_service

    if _session_service is None:
        _session_service = SessionService()
        await _session_service.initialize()

    return _session_service


async def reset_session_service() -> None:
    """
    Reset the global SessionService instance for test isolation.

    Properly closes any active connections before resetting.
    """
    global _session_service
    if _session_service is not None:
        if _session_service._store is not None:
            try:
                await _session_service._store.disconnect()
            except Exception:
                pass
        _session_service = None
