"""
History Middleware for FastAPI

Option C: Use Redis-based shared history to avoid passing history via HTTP.

Instead of:
    Client → API (history) → Orchestrator (history) → Agent (history)

We do:
    Client → API (save to Redis, pass session_id)
           → Orchestrator (read from Redis by session_id)
           → Agent (read from Redis by session_id)

Benefits:
- Smaller HTTP payloads
- Single source of truth
- Automatic sliding window
- Cross-service history sharing
"""

import logging
from typing import Optional, Callable, List, Dict, Any
from functools import wraps

logger = logging.getLogger(__name__)


class HistoryMiddleware:
    """
    Middleware for managing conversation history via Redis.

    Usage in FastAPI:

    ```python
    from core.history_middleware import HistoryMiddleware

    # Initialize once at startup
    history_mw = HistoryMiddleware(redis_url="redis://localhost:6379")

    @app.post("/query")
    async def query(request: QueryRequest):
        # Auto-load history from Redis
        history = await history_mw.get_history(request.session_id)

        # Process with history
        response = await agent.process(
            message=request.query,
            history=history
        )

        # Auto-save response to history
        await history_mw.append_exchange(
            session_id=request.session_id,
            user_message=request.query,
            assistant_message=response
        )

        return {"response": response}
    ```
    """

    def __init__(
        self,
        redis_url: str = None,
        max_messages: int = 20,
        ttl_hours: int = 24,
        key_prefix: str = "chat:history:",
    ):
        """
        Initialize history middleware.

        Args:
            redis_url: Redis connection URL
            max_messages: Maximum messages to keep (sliding window)
            ttl_hours: History TTL in hours
            key_prefix: Redis key prefix
        """
        self.redis_url = redis_url
        self.max_messages = max_messages
        self.ttl_hours = ttl_hours
        self.key_prefix = key_prefix
        self._store = None
        self._initialized = False

    async def initialize(self):
        """Initialize Redis connection."""
        if self._initialized:
            return

        try:
            from core.conversation_history import (
                get_history_store,
                HistoryConfig,
            )

            config = HistoryConfig(
                max_messages=self.max_messages,
                redis_key_prefix=self.key_prefix,
                ttl_hours=self.ttl_hours,
            )

            self._store = await get_history_store(
                redis_url=self.redis_url,
                config=config,
            )
            self._initialized = True
            logger.info("History middleware initialized with Redis")

        except Exception as e:
            logger.warning(f"Failed to initialize Redis store: {e}, using in-memory")
            from core.conversation_history import InMemoryHistoryStore, HistoryConfig

            config = HistoryConfig(max_messages=self.max_messages)
            self._store = InMemoryHistoryStore(config)
            self._initialized = True

    async def get_history(
        self,
        session_id: str,
        fallback_history: List[Dict[str, str]] = None
    ) -> List[Dict[str, str]]:
        """
        Get history for session.

        First tries Redis, falls back to provided history if Redis fails.

        Args:
            session_id: Session identifier
            fallback_history: History from request (fallback)

        Returns:
            List of messages
        """
        await self.initialize()

        try:
            history = await self._store.get(session_id)
            if history:
                logger.debug(f"Loaded {len(history)} messages from Redis for {session_id}")
                return history
        except Exception as e:
            logger.warning(f"Failed to get history from Redis: {e}")

        # Fallback to provided history
        if fallback_history:
            logger.debug(f"Using fallback history: {len(fallback_history)} messages")
            return fallback_history

        return []

    async def save_history(
        self,
        session_id: str,
        history: List[Dict[str, str]]
    ) -> bool:
        """
        Save history for session.

        Args:
            session_id: Session identifier
            history: Messages to save

        Returns:
            Success status
        """
        await self.initialize()

        try:
            await self._store.save(session_id, history)
            logger.debug(f"Saved {len(history)} messages to Redis for {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to save history: {e}")
            return False

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str
    ) -> bool:
        """
        Append a single message to history.

        Args:
            session_id: Session identifier
            role: Message role ("user" or "assistant")
            content: Message content

        Returns:
            Success status
        """
        await self.initialize()

        try:
            await self._store.append(session_id, {"role": role, "content": content})
            return True
        except Exception as e:
            logger.error(f"Failed to append message: {e}")
            return False

    async def append_exchange(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str
    ) -> bool:
        """
        Append user-assistant exchange to history.

        Args:
            session_id: Session identifier
            user_message: User's message
            assistant_message: Assistant's response

        Returns:
            Success status
        """
        await self.initialize()

        try:
            if hasattr(self._store, 'append_pair'):
                await self._store.append_pair(
                    session_id, user_message, assistant_message
                )
            else:
                await self._store.append(
                    session_id, {"role": "user", "content": user_message}
                )
                await self._store.append(
                    session_id, {"role": "assistant", "content": assistant_message}
                )
            return True
        except Exception as e:
            logger.error(f"Failed to append exchange: {e}")
            return False

    async def clear_history(self, session_id: str) -> bool:
        """Clear history for session."""
        await self.initialize()

        try:
            await self._store.clear(session_id)
            return True
        except Exception as e:
            logger.error(f"Failed to clear history: {e}")
            return False


# Global middleware instance
_middleware: Optional[HistoryMiddleware] = None


def get_history_middleware(
    redis_url: str = None,
    **kwargs
) -> HistoryMiddleware:
    """
    Get or create global history middleware.

    Args:
        redis_url: Redis URL (uses env var if not provided)
        **kwargs: Additional HistoryMiddleware arguments

    Returns:
        HistoryMiddleware instance
    """
    global _middleware

    if _middleware is None:
        import os
        url = redis_url or os.getenv("REDIS_URL")
        _middleware = HistoryMiddleware(redis_url=url, **kwargs)

    return _middleware


def with_history(session_id_param: str = "session_id"):
    """
    Decorator that automatically loads history for endpoint.

    Usage:
    ```python
    @app.post("/query")
    @with_history()
    async def query(request: QueryRequest, history: list = None):
        # history is auto-populated from Redis
        ...
    ```
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Get session_id from kwargs
            session_id = kwargs.get(session_id_param)
            if not session_id:
                # Try to get from request object
                request = kwargs.get("request")
                if request and hasattr(request, session_id_param):
                    session_id = getattr(request, session_id_param)

            if session_id:
                middleware = get_history_middleware()
                fallback = kwargs.get("history")
                kwargs["history"] = await middleware.get_history(
                    session_id, fallback
                )

            return await func(*args, **kwargs)

        return wrapper
    return decorator


# Convenience functions
async def load_history(session_id: str) -> List[Dict[str, str]]:
    """Load history for session from Redis."""
    middleware = get_history_middleware()
    return await middleware.get_history(session_id)


async def save_exchange(
    session_id: str,
    user_message: str,
    assistant_message: str
) -> bool:
    """Save user-assistant exchange to Redis."""
    middleware = get_history_middleware()
    return await middleware.append_exchange(
        session_id, user_message, assistant_message
    )


def reset_history_middleware() -> None:
    """Reset the global history middleware for test isolation."""
    global _middleware
    _middleware = None
