"""Redis-based Chat Store for persistent conversation history.

Provides session-based storage with automatic TTL management.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Check for redis availability
try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None


@dataclass
class ChatMessage:
    """A single chat message."""

    role: str
    content: str
    timestamp: str
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "metadata": self.metadata or {},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        """Create from dictionary."""
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            metadata=data.get("metadata"),
        )


@dataclass
class RedisChatStoreConfig:
    """Configuration for Redis Chat Store."""

    # Connection
    url: Optional[str] = None
    host: str = "localhost"
    port: int = 6379
    password: Optional[str] = None
    db: int = 0

    # Chat settings
    history_ttl: int = 86400  # 24 hours
    max_messages: int = 100   # Max messages per session
    max_tokens: int = 8000    # Max tokens per session (for token-based truncation)
    token_warning_threshold: float = 0.8  # Warn when reaching 80% of max_tokens

    # Summarization settings
    enable_summarization: bool = True  # Summarize before truncating
    summarization_min_messages: int = 5  # Min messages to trigger summarization

    # Key prefixes
    key_prefix: str = "chat"

    # Shared pool support (Task 1.3.4)
    use_shared_pool: bool = False

    def get_url(self) -> str:
        """Get Redis connection URL."""
        if self.url:
            return self.url
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class RedisChatStore:
    """Redis-based storage for chat conversation history.

    Features:
    - Session-based message storage
    - Automatic TTL for session expiration
    - Message limit per session
    - Token-based truncation
    - Metadata support

    Example:
        store = RedisChatStore(config)
        await store.connect()

        # Add messages
        await store.add_message("session123", "user", "Hello!")
        await store.add_message("session123", "assistant", "Hi there!")

        # Get history
        history = await store.get_history("session123", limit=10)

        # Clear session
        await store.clear_session("session123")
    """

    def __init__(
        self,
        config: Optional[RedisChatStoreConfig] = None,
        redis_client: Optional["redis.Redis"] = None,
    ):
        """Initialize Redis Chat Store.

        Args:
            config: Store configuration
            redis_client: Optional shared Redis client (Task 1.3.4)

        Raises:
            RuntimeError: If redis package is not installed
        """
        if not REDIS_AVAILABLE:
            raise RuntimeError("redis package not installed. Run: pip install redis")

        self.config = config or RedisChatStoreConfig()
        self._client: Optional[redis.Redis] = redis_client
        self._connected = redis_client is not None
        self._using_shared_client = redis_client is not None
        self._token_manager = None

    def _get_token_manager(self):
        """Lazy load token manager."""
        if self._token_manager is None:
            try:
                from llm_core import get_token_manager
                self._token_manager = get_token_manager()
            except ImportError:
                logger.warning("llm_core not available, using fallback token estimation")
                self._token_manager = None
        return self._token_manager

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if not text:
            return 0
        manager = self._get_token_manager()
        if manager:
            return manager.count_tokens(text)
        # Fallback: rough estimation (1 token ~= 4 chars)
        return len(text) // 4

    @property
    def is_connected(self) -> bool:
        """Check if connected to Redis."""
        return self._connected and self._client is not None

    def _messages_key(self, session_id: str) -> str:
        """Get Redis key for session messages."""
        return f"{self.config.key_prefix}:session:{session_id}:messages"

    def _metadata_key(self, session_id: str) -> str:
        """Get Redis key for session metadata."""
        return f"{self.config.key_prefix}:session:{session_id}:metadata"

    def _tokens_key(self, session_id: str) -> str:
        """Get Redis key for session token count."""
        return f"{self.config.key_prefix}:session:{session_id}:tokens"

    def _archive_key(self, session_id: str) -> str:
        """Get Redis key for archived messages."""
        return f"{self.config.key_prefix}:session:{session_id}:archive"

    def _summary_key(self, session_id: str) -> str:
        """Get Redis key for conversation summary."""
        return f"{self.config.key_prefix}:session:{session_id}:summary"

    async def connect(self) -> bool:
        """Connect to Redis server.

        Returns:
            True if connected successfully
        """
        if self._connected:
            return True

        try:
            # Use existing shared client if provided (Task 1.3.4)
            if self._client is None:
                self._client = redis.from_url(
                    self.config.get_url(),
                    decode_responses=True
                )
            # Test connection
            await self._client.ping()
            self._connected = True
            logger.info(f"RedisChatStore connected to {self.config.host}:{self.config.port}")
            return True
        except Exception as e:
            logger.error(f"RedisChatStore connection failed: {e}")
            self._connected = False
            return False

    async def disconnect(self) -> None:
        """Disconnect from Redis."""
        if self._client:
            # Don't close shared client - lifecycle managed externally (Task 1.3.4)
            if not self._using_shared_client:
                await self._client.close()
            self._client = None
            self._connected = False
            logger.info("RedisChatStore disconnected")

    async def _ensure_connected(self) -> None:
        """Ensure connection is established."""
        if not self.is_connected:
            await self.connect()

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Add a message to session history.

        Uses Redis pipeline to batch operations and reduce network round-trips.
        With remote Redis (~100ms latency), this reduces from ~800ms to ~200ms.

        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional metadata

        Returns:
            True if successful
        """
        await self._ensure_connected()

        try:
            # Count tokens for new message
            new_tokens = self._count_tokens(content)

            message = ChatMessage(
                role=role,
                content=content,
                timestamp=datetime.now().isoformat(),
                metadata={**(metadata or {}), "tokens": new_tokens},
            )

            key = self._messages_key(session_id)
            tokens_key = self._tokens_key(session_id)
            metadata_key = self._metadata_key(session_id)

            # === PIPELINE 1: Read current state ===
            pipe = self._client.pipeline()
            pipe.get(tokens_key)
            pipe.llen(key)
            pipe.get(metadata_key)
            results = await pipe.execute()

            current_tokens = int(results[0]) if results[0] else 0
            current_count = int(results[1]) if results[1] else 0
            existing_metadata = json.loads(results[2]) if results[2] else {}

            # Check if we need to truncate by tokens
            total_tokens = current_tokens + new_tokens
            if total_tokens > self.config.max_tokens:
                # Archive and truncate old messages (this is rare, keep separate)
                await self._truncate_by_tokens(
                    session_id,
                    target_tokens=int(self.config.max_tokens * 0.7)
                )
                current_tokens = await self._get_session_tokens(session_id)
                total_tokens = current_tokens + new_tokens

            # Warn if approaching token limit
            token_ratio = total_tokens / self.config.max_tokens
            if token_ratio >= self.config.token_warning_threshold:
                logger.warning(
                    "session_near_token_limit",
                    session_id=session_id,
                    current_tokens=total_tokens,
                    max_tokens=self.config.max_tokens,
                    utilization=f"{token_ratio:.1%}",
                )

            # === PIPELINE 2: Write all updates ===
            pipe = self._client.pipeline()

            # Add message to list
            pipe.rpush(key, json.dumps(message.to_dict()))

            # Update token count with TTL
            pipe.set(tokens_key, total_tokens)
            pipe.expire(tokens_key, self.config.history_ttl)

            # Trim if needed (check before pipeline, execute in pipeline)
            new_count = current_count + 1
            if new_count > self.config.max_messages:
                pipe.ltrim(key, -self.config.max_messages, -1)
                new_count = self.config.max_messages

            # Refresh message list TTL
            pipe.expire(key, self.config.history_ttl)

            # Update metadata in same pipeline
            existing_metadata.update({
                "last_message_at": message.timestamp,
                "message_count": new_count,
                "total_tokens": total_tokens,
            })
            pipe.setex(metadata_key, self.config.history_ttl, json.dumps(existing_metadata))

            # Execute all writes in single round-trip
            await pipe.execute()

            logger.debug(
                f"Added message to session {session_id} (role={role}, tokens={new_tokens})"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to add message: {e}")
            return False

    async def _get_session_tokens(self, session_id: str) -> int:
        """Get total token count for a session."""
        try:
            tokens_key = self._tokens_key(session_id)
            tokens = await self._client.get(tokens_key)
            return int(tokens) if tokens else 0
        except Exception:
            return 0

    async def _truncate_by_tokens(
        self,
        session_id: str,
        target_tokens: int,
    ) -> int:
        """Truncate messages to fit within target token count.

        Archives removed messages before deletion.

        Args:
            session_id: Session identifier
            target_tokens: Target token count to keep

        Returns:
            Number of messages removed
        """
        try:
            key = self._messages_key(session_id)
            raw_messages = await self._client.lrange(key, 0, -1)

            if not raw_messages:
                return 0

            # Calculate tokens from oldest to newest, find cutoff point
            messages_to_keep = []
            messages_to_archive = []
            total_kept_tokens = 0

            # Process from newest to oldest (we want to keep newest)
            for raw in reversed(raw_messages):
                try:
                    msg = json.loads(raw)
                    msg_tokens = msg.get("metadata", {}).get("tokens", 0)
                    if msg_tokens == 0:
                        msg_tokens = self._count_tokens(msg.get("content", ""))

                    if total_kept_tokens + msg_tokens <= target_tokens:
                        messages_to_keep.insert(0, raw)
                        total_kept_tokens += msg_tokens
                    else:
                        messages_to_archive.insert(0, raw)
                except json.JSONDecodeError:
                    continue

            if messages_to_archive:
                # Summarize archived messages if enabled
                if (self.config.enable_summarization and
                    len(messages_to_archive) >= self.config.summarization_min_messages):
                    # Parse messages for summarization
                    parsed_messages = []
                    for raw in messages_to_archive:
                        try:
                            msg = json.loads(raw)
                            parsed_messages.append({
                                "role": msg["role"],
                                "content": msg["content"],
                            })
                        except json.JSONDecodeError:
                            continue

                    # Generate and save summary
                    summary = await self._summarize_messages(parsed_messages)
                    if summary:
                        # Append to existing summary if any
                        existing_summary = await self.get_summary(session_id)
                        if existing_summary:
                            summary = f"{existing_summary}\n\n[Continued]: {summary}"
                        await self.set_summary(session_id, summary)

                # Archive old messages
                archive_key = self._archive_key(session_id)
                await self._client.rpush(archive_key, *messages_to_archive)
                await self._client.expire(archive_key, self.config.history_ttl * 7)  # Keep archive longer

                # Replace messages list with kept messages
                await self._client.delete(key)
                if messages_to_keep:
                    await self._client.rpush(key, *messages_to_keep)
                    await self._client.expire(key, self.config.history_ttl)

                # Update token count
                tokens_key = self._tokens_key(session_id)
                await self._client.set(tokens_key, total_kept_tokens)

                logger.info(
                    "session_truncated_by_tokens",
                    session_id=session_id,
                    messages_archived=len(messages_to_archive),
                    messages_kept=len(messages_to_keep),
                    tokens_kept=total_kept_tokens,
                    summarized=self.config.enable_summarization,
                )

            return len(messages_to_archive)

        except Exception as e:
            logger.error(f"Failed to truncate by tokens: {e}")
            return 0

    async def _archive_oldest_messages(
        self,
        session_id: str,
        count: int,
    ) -> bool:
        """Archive oldest messages before LTRIM.

        Args:
            session_id: Session identifier
            count: Number of oldest messages to archive

        Returns:
            True if successful
        """
        try:
            if count <= 0:
                return True

            key = self._messages_key(session_id)
            archive_key = self._archive_key(session_id)

            # Get oldest messages to archive
            messages_to_archive = await self._client.lrange(key, 0, count - 1)

            if messages_to_archive:
                # Add to archive
                await self._client.rpush(archive_key, *messages_to_archive)
                await self._client.expire(archive_key, self.config.history_ttl * 7)

                logger.info(
                    "messages_archived",
                    session_id=session_id,
                    count=len(messages_to_archive),
                )

            return True

        except Exception as e:
            logger.error(f"Failed to archive messages: {e}")
            return False

    async def get_archived_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Get archived messages for a session.

        Args:
            session_id: Session identifier
            limit: Maximum messages to return

        Returns:
            List of archived messages
        """
        await self._ensure_connected()

        try:
            archive_key = self._archive_key(session_id)
            start = -limit if limit else 0
            raw_messages = await self._client.lrange(archive_key, start, -1)

            messages = []
            for raw in raw_messages:
                try:
                    msg = json.loads(raw)
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"],
                        "timestamp": msg.get("timestamp"),
                    })
                except json.JSONDecodeError:
                    continue

            return messages

        except Exception as e:
            logger.error(f"Failed to get archived messages: {e}")
            return []

    async def _summarize_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> Optional[str]:
        """Summarize a list of messages using LLM.

        Args:
            messages: List of message dicts to summarize

        Returns:
            Summary text or None if failed
        """
        if not messages:
            return None

        try:
            from llm_core import LLMCore, get_llm_config

            llm = LLMCore(get_llm_config())
            await llm.initialize()

            # Format messages for summarization
            conversation = "\n".join([
                f"{msg['role'].upper()}: {msg['content']}"
                for msg in messages
            ])

            summary_prompt = f"""Summarize the following conversation concisely, capturing the key points and context:

{conversation}

Summary (in Vietnamese if the conversation is in Vietnamese):"""

            summary = await llm.generate(
                prompt=summary_prompt,
                max_tokens=500,
            )

            await llm.close()

            logger.info(
                "messages_summarized",
                message_count=len(messages),
                summary_length=len(summary) if summary else 0,
            )

            return summary

        except ImportError:
            logger.warning("llm_core not available for summarization")
            return None
        except Exception as e:
            logger.error(f"Failed to summarize messages: {e}")
            return None

    async def set_summary(
        self,
        session_id: str,
        summary: str,
    ) -> bool:
        """Set conversation summary for a session.

        Args:
            session_id: Session identifier
            summary: Summary text

        Returns:
            True if successful
        """
        await self._ensure_connected()

        try:
            summary_key = self._summary_key(session_id)
            await self._client.setex(
                summary_key,
                self.config.history_ttl,
                summary,
            )
            return True
        except Exception as e:
            logger.error(f"Failed to set summary: {e}")
            return False

    async def get_summary(self, session_id: str) -> Optional[str]:
        """Get conversation summary for a session.

        Args:
            session_id: Session identifier

        Returns:
            Summary text or None
        """
        await self._ensure_connected()

        try:
            summary_key = self._summary_key(session_id)
            return await self._client.get(summary_key)
        except Exception:
            return None

    async def get_history_with_summary(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Get conversation history with summary prepended if available.

        If a summary exists (from truncated older messages), it will be
        added as the first system message.

        Args:
            session_id: Session identifier
            limit: Maximum messages to return

        Returns:
            List of message dicts, potentially with summary as first message
        """
        messages = await self.get_history(session_id, limit)
        summary = await self.get_summary(session_id)

        if summary:
            # Prepend summary as system context
            summary_message = {
                "role": "system",
                "content": f"[Previous conversation summary]: {summary}",
            }
            return [summary_message] + messages

        return messages

    async def get_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Get conversation history for a session.

        Args:
            session_id: Session identifier
            limit: Maximum messages to return (None = all)
            offset: Number of messages to skip from end

        Returns:
            List of message dicts with role and content
        """
        await self._ensure_connected()

        try:
            key = self._messages_key(session_id)

            # Calculate range
            if limit:
                start = -(limit + offset) if offset else -limit
                end = -1 - offset if offset else -1
            else:
                start = 0
                end = -1 - offset if offset else -1

            # Get messages
            raw_messages = await self._client.lrange(key, start, end)

            messages = []
            for raw in raw_messages:
                try:
                    msg = json.loads(raw)
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"],
                    })
                except json.JSONDecodeError:
                    continue

            # Refresh TTL on access
            await self._client.expire(key, self.config.history_ttl)

            return messages

        except Exception as e:
            logger.error(f"Failed to get history: {e}")
            return []

    async def get_full_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List[ChatMessage]:
        """Get full conversation history with metadata.

        Args:
            session_id: Session identifier
            limit: Maximum messages to return

        Returns:
            List of ChatMessage objects
        """
        await self._ensure_connected()

        try:
            key = self._messages_key(session_id)

            start = -limit if limit else 0
            raw_messages = await self._client.lrange(key, start, -1)

            messages = []
            for raw in raw_messages:
                try:
                    msg = json.loads(raw)
                    messages.append(ChatMessage.from_dict(msg))
                except json.JSONDecodeError:
                    continue

            return messages

        except Exception as e:
            logger.error(f"Failed to get full history: {e}")
            return []

    async def clear_session(self, session_id: str) -> bool:
        """Clear all messages for a session.

        Args:
            session_id: Session identifier

        Returns:
            True if successful
        """
        await self._ensure_connected()

        try:
            keys = [
                self._messages_key(session_id),
                self._metadata_key(session_id),
                self._tokens_key(session_id),
                self._archive_key(session_id),
                self._summary_key(session_id),
            ]
            await self._client.delete(*keys)
            logger.info(f"Cleared session {session_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to clear session: {e}")
            return False

    async def session_exists(self, session_id: str) -> bool:
        """Check if a session exists.

        Args:
            session_id: Session identifier

        Returns:
            True if session exists
        """
        await self._ensure_connected()

        try:
            key = self._messages_key(session_id)
            return await self._client.exists(key) > 0
        except Exception:
            return False

    async def get_session_metadata(
        self,
        session_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Get session metadata.

        Args:
            session_id: Session identifier

        Returns:
            Metadata dict or None
        """
        await self._ensure_connected()

        try:
            key = self._metadata_key(session_id)
            data = await self._client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception:
            return None

    async def _update_session_metadata(
        self,
        session_id: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Update session metadata."""
        try:
            key = self._metadata_key(session_id)

            # Get existing metadata
            existing = await self.get_session_metadata(session_id) or {}
            existing.update(metadata)

            # Save
            await self._client.setex(
                key,
                self.config.history_ttl,
                json.dumps(existing),
            )
        except Exception as e:
            logger.error(f"Failed to update metadata: {e}")

    async def set_session_metadata(
        self,
        session_id: str,
        metadata: Dict[str, Any],
    ) -> bool:
        """Set session metadata.

        Args:
            session_id: Session identifier
            metadata: Metadata to store

        Returns:
            True if successful
        """
        await self._ensure_connected()

        try:
            key = self._metadata_key(session_id)
            await self._client.setex(
                key,
                self.config.history_ttl,
                json.dumps(metadata),
            )
            return True
        except Exception as e:
            logger.error(f"Failed to set metadata: {e}")
            return False

    async def get_message_count(self, session_id: str) -> int:
        """Get number of messages in a session.

        Args:
            session_id: Session identifier

        Returns:
            Message count
        """
        await self._ensure_connected()

        try:
            key = self._messages_key(session_id)
            return await self._client.llen(key)
        except Exception:
            return 0

    async def get_active_sessions(self, pattern: str = "*") -> List[str]:
        """Get list of active session IDs.

        Args:
            pattern: Optional pattern to filter sessions

        Returns:
            List of session IDs
        """
        await self._ensure_connected()

        try:
            key_pattern = f"{self.config.key_prefix}:session:{pattern}:messages"
            keys = []

            async for key in self._client.scan_iter(match=key_pattern, count=100):
                # Extract session_id from key
                parts = key.split(":")
                if len(parts) >= 3:
                    keys.append(parts[2])

            return keys

        except Exception as e:
            logger.error(f"Failed to get active sessions: {e}")
            return []

    async def extend_session_ttl(
        self,
        session_id: str,
        ttl: Optional[int] = None,
    ) -> bool:
        """Extend session TTL.

        Args:
            session_id: Session identifier
            ttl: New TTL in seconds (default: config.history_ttl)

        Returns:
            True if successful
        """
        await self._ensure_connected()

        try:
            ttl = ttl or self.config.history_ttl
            keys = [
                self._messages_key(session_id),
                self._metadata_key(session_id),
            ]
            for key in keys:
                if await self._client.exists(key):
                    await self._client.expire(key, ttl)
            return True
        except Exception:
            return False


# Factory function
_store_instance: Optional[RedisChatStore] = None


async def get_redis_chat_store(
    config: Optional[RedisChatStoreConfig] = None,
) -> RedisChatStore:
    """Get or create global Redis Chat Store instance.

    Args:
        config: Optional configuration (used only on first call)

    Returns:
        RedisChatStore instance
    """
    global _store_instance

    if _store_instance is None:
        _store_instance = RedisChatStore(config)
        await _store_instance.connect()

    return _store_instance


async def reset_redis_chat_store() -> None:
    """Reset the global Redis Chat Store for test isolation."""
    global _store_instance
    if _store_instance is not None:
        await _store_instance.disconnect()
        _store_instance = None
