"""
Conversation History Management

Provides:
- Sliding window for history truncation (Option A)
- Redis-based shared history storage (Option C)
- History utilities for all services
"""

import json
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


# ============================================================================
# Option A: Sliding Window Configuration
# ============================================================================

@dataclass
class HistoryConfig:
    """Configuration for conversation history management."""

    # Sliding window settings
    max_messages: int = 20
    max_tokens_estimate: int = 8000  # Rough estimate, 1 message ~ 100-500 tokens

    # Redis settings (Option C)
    redis_key_prefix: str = "chat:history:"
    ttl_hours: int = 24

    # Truncation strategy
    keep_system_messages: bool = True
    preserve_pairs: bool = True  # Keep user-assistant pairs together


DEFAULT_CONFIG = HistoryConfig()


# ============================================================================
# Option A: Sliding Window Functions
# ============================================================================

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
                # Handle both dict format and object format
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
                logger.debug(f"Removing orphaned tool message with id: {tool_call_id}")
                continue
        result.append(msg)

    if removed_count > 0:
        logger.warning(
            f"Removed {removed_count} orphaned tool response(s) without matching tool_calls"
        )

    return result


def truncate_history(
    history: List[Dict[str, str]],
    max_messages: int = None,
    config: HistoryConfig = None
) -> List[Dict[str, str]]:
    """
    Truncate history to fit within sliding window.

    Handles tool_calls and tool response pairs correctly to avoid OpenAI API errors.

    Args:
        history: List of {"role": "user"|"assistant"|"tool", "content": "..."}
        max_messages: Override max messages (uses config default if None)
        config: History configuration

    Returns:
        Truncated history list
    """
    if not history:
        return []

    cfg = config or DEFAULT_CONFIG
    max_msgs = max_messages or cfg.max_messages

    if len(history) <= max_msgs:
        # Still ensure tool pairs are valid even if no truncation needed
        return _ensure_tool_pairs(history)

    if cfg.preserve_pairs:
        # Ensure we keep complete user-assistant pairs
        truncated = history[-max_msgs:]

        # If first message is assistant, remove it to start with user
        if truncated and truncated[0].get("role") == "assistant":
            truncated = truncated[1:]

        # If first message is tool, remove it (orphaned tool response)
        while truncated and truncated[0].get("role") == "tool":
            truncated = truncated[1:]

        # Ensure tool_calls and tool responses are properly paired
        truncated = _ensure_tool_pairs(truncated)

        return truncated

    result = history[-max_msgs:]
    return _ensure_tool_pairs(result)


def estimate_tokens(history: List[Dict[str, str]]) -> int:
    """
    Estimate token count for history.
    Rough estimate: ~4 chars per token for Vietnamese/English mix.
    """
    total_chars = sum(len(msg.get("content", "")) for msg in history)
    return total_chars // 4


def truncate_by_tokens(
    history: List[Dict[str, str]],
    max_tokens: int = None,
    config: HistoryConfig = None
) -> List[Dict[str, str]]:
    """
    Truncate history to fit within token limit.

    Args:
        history: Message history
        max_tokens: Maximum estimated tokens
        config: History configuration

    Returns:
        Truncated history
    """
    if not history:
        return []

    cfg = config or DEFAULT_CONFIG
    max_tok = max_tokens or cfg.max_tokens_estimate

    # Start from the end and work backwards
    result = []
    current_tokens = 0

    for msg in reversed(history):
        msg_tokens = len(msg.get("content", "")) // 4
        if current_tokens + msg_tokens > max_tok:
            break
        result.insert(0, msg)
        current_tokens += msg_tokens

    return result


# ============================================================================
# Option C: Redis-based Shared History
# ============================================================================

class HistoryStore(ABC):
    """Abstract base for history storage backends."""

    @abstractmethod
    async def get(self, session_id: str) -> List[Dict[str, str]]:
        """Get history for session."""
        pass

    @abstractmethod
    async def save(self, session_id: str, history: List[Dict[str, str]]) -> None:
        """Save history for session."""
        pass

    @abstractmethod
    async def append(self, session_id: str, message: Dict[str, str]) -> None:
        """Append a single message to history."""
        pass

    @abstractmethod
    async def clear(self, session_id: str) -> None:
        """Clear history for session."""
        pass


class RedisHistoryStore(HistoryStore):
    """
    Redis-based history storage.

    Allows agents to read history by session_id without
    receiving it via HTTP (reducing payload size).
    """

    def __init__(
        self,
        redis_client,
        config: HistoryConfig = None
    ):
        """
        Initialize Redis history store.

        Args:
            redis_client: aioredis client instance
            config: History configuration
        """
        self.redis = redis_client
        self.config = config or DEFAULT_CONFIG

    def _key(self, session_id: str) -> str:
        """Generate Redis key for session."""
        return f"{self.config.redis_key_prefix}{session_id}"

    async def get(self, session_id: str) -> List[Dict[str, str]]:
        """Get history from Redis."""
        try:
            key = self._key(session_id)
            data = await self.redis.get(key)

            if data:
                history = json.loads(data)
                # Apply sliding window on read
                return truncate_history(history, config=self.config)

            return []
        except Exception as e:
            logger.error(f"Failed to get history from Redis: {e}")
            return []

    async def save(self, session_id: str, history: List[Dict[str, str]]) -> None:
        """Save history to Redis with TTL."""
        try:
            key = self._key(session_id)
            # Apply sliding window before saving
            truncated = truncate_history(history, config=self.config)

            await self.redis.set(
                key,
                json.dumps(truncated, ensure_ascii=False),
                ex=self.config.ttl_hours * 3600
            )
        except Exception as e:
            logger.error(f"Failed to save history to Redis: {e}")

    async def append(self, session_id: str, message: Dict[str, str]) -> None:
        """Append message and maintain sliding window."""
        try:
            history = await self.get(session_id)
            history.append(message)
            await self.save(session_id, history)
        except Exception as e:
            logger.error(f"Failed to append to history: {e}")

    async def append_pair(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str
    ) -> None:
        """Append user-assistant pair atomically."""
        try:
            history = await self.get(session_id)
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": assistant_message})
            await self.save(session_id, history)
        except Exception as e:
            logger.error(f"Failed to append pair to history: {e}")

    async def clear(self, session_id: str) -> None:
        """Clear history for session."""
        try:
            key = self._key(session_id)
            await self.redis.delete(key)
        except Exception as e:
            logger.error(f"Failed to clear history: {e}")

    async def get_metadata(self, session_id: str) -> Dict[str, Any]:
        """Get metadata about session history."""
        history = await self.get(session_id)
        return {
            "session_id": session_id,
            "message_count": len(history),
            "estimated_tokens": estimate_tokens(history),
        }


class InMemoryHistoryStore(HistoryStore):
    """
    In-memory history storage for testing/development.
    """

    def __init__(self, config: HistoryConfig = None):
        self.config = config or DEFAULT_CONFIG
        self._store: Dict[str, List[Dict[str, str]]] = {}

    async def get(self, session_id: str) -> List[Dict[str, str]]:
        history = self._store.get(session_id, [])
        return truncate_history(history, config=self.config)

    async def save(self, session_id: str, history: List[Dict[str, str]]) -> None:
        self._store[session_id] = truncate_history(history, config=self.config)

    async def append(self, session_id: str, message: Dict[str, str]) -> None:
        if session_id not in self._store:
            self._store[session_id] = []
        self._store[session_id].append(message)
        # Apply sliding window
        self._store[session_id] = truncate_history(
            self._store[session_id], config=self.config
        )

    async def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)


# ============================================================================
# Factory and Singleton
# ============================================================================

_history_store: Optional[HistoryStore] = None


async def get_history_store(
    redis_url: str = None,
    config: HistoryConfig = None
) -> HistoryStore:
    """
    Get or create history store singleton.

    Args:
        redis_url: Redis connection URL (if None, uses in-memory store)
        config: History configuration

    Returns:
        HistoryStore instance
    """
    global _history_store

    if _history_store is None:
        if redis_url:
            try:
                import redis.asyncio as aioredis
                redis_client = aioredis.from_url(redis_url)
                _history_store = RedisHistoryStore(redis_client, config)
                logger.info("Using Redis history store")
            except ImportError:
                logger.warning("aioredis not available, using in-memory store")
                _history_store = InMemoryHistoryStore(config)
        else:
            _history_store = InMemoryHistoryStore(config)
            logger.info("Using in-memory history store")

    return _history_store


def set_history_store(store: HistoryStore) -> None:
    """Set custom history store instance."""
    global _history_store
    _history_store = store


def reset_history_store() -> None:
    """Reset the global history store for test isolation."""
    global _history_store
    _history_store = None


# ============================================================================
# Utility Functions
# ============================================================================

def format_history_for_llm(
    history: List[Dict[str, str]],
    include_system: bool = False
) -> List[Dict[str, str]]:
    """
    Format history for LLM consumption.

    Args:
        history: Raw history list
        include_system: Include system messages

    Returns:
        Formatted message list
    """
    if include_system:
        return history

    return [msg for msg in history if msg.get("role") != "system"]


def merge_histories(
    *histories: List[Dict[str, str]],
    config: HistoryConfig = None
) -> List[Dict[str, str]]:
    """
    Merge multiple history sources and truncate.

    Useful when combining history from different sources.
    """
    merged = []
    for h in histories:
        if h:
            merged.extend(h)

    return truncate_history(merged, config=config)


def create_message(role: str, content: str) -> Dict[str, str]:
    """Create a properly formatted message dict."""
    return {"role": role, "content": content}


def create_user_message(content: str) -> Dict[str, str]:
    """Create a user message."""
    return create_message("user", content)


def create_assistant_message(content: str) -> Dict[str, str]:
    """Create an assistant message."""
    return create_message("assistant", content)
