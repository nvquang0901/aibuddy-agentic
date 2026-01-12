"""Redis-backed Short-term Memory.

Extends ShortTermMemory to persist conversation history in Redis.
Falls back to in-memory storage if Redis is unavailable.
"""

from typing import Any, Dict, List, Optional
import structlog

from agent_commons.memory.base import MemoryConfig, MemoryItem
from agent_commons.memory.short_term import ShortTermMemory
from agent_commons.memory.stores.redis_store import (
    RedisChatStore,
    RedisChatStoreConfig,
)

logger = structlog.get_logger(__name__)


class RedisShortTermMemory(ShortTermMemory):
    """Redis-backed short-term memory for conversation context.

    Extends ShortTermMemory to persist messages in Redis while maintaining
    the same interface. Falls back to in-memory storage if Redis is unavailable.

    Features:
    - Persistent storage across restarts
    - Automatic session management via session_id
    - TTL-based expiration
    - Seamless fallback to in-memory

    Example:
        memory = RedisShortTermMemory(
            config=MemoryConfig(),
            session_id="user123-session456",
            redis_config=RedisChatStoreConfig(host="localhost", port=6379),
        )
        await memory.initialize()

        # Use like normal ShortTermMemory
        await memory.add_user_message("Hello!")
        await memory.add_assistant_message("Hi there!")
        history = await memory.get_conversation_history()
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        session_id: Optional[str] = None,
        redis_config: Optional[RedisChatStoreConfig] = None,
        redis_store: Optional[RedisChatStore] = None,
    ):
        """Initialize Redis-backed short-term memory.

        Args:
            config: Memory configuration
            session_id: Session identifier (required for Redis storage)
            redis_config: Redis configuration
            redis_store: Optional pre-configured Redis store
        """
        super().__init__(config=config, session_id=session_id)

        self._redis_store = redis_store
        self._redis_config = redis_config or RedisChatStoreConfig()
        self._redis_available = False
        self._initialized = False

    async def initialize(self) -> bool:
        """Initialize Redis connection and load existing history.

        Returns:
            True if Redis is available, False if using fallback
        """
        if self._initialized:
            return self._redis_available

        if not self.session_id:
            logger.warning("No session_id provided, using in-memory only")
            self._redis_available = False
            self._initialized = True
            return False

        try:
            # Create or use provided store
            if self._redis_store is None:
                self._redis_store = RedisChatStore(self._redis_config)

            # Connect
            connected = await self._redis_store.connect()

            if connected:
                # Load existing history into in-memory cache
                await self._load_from_redis()
                self._redis_available = True
                logger.info(f"RedisShortTermMemory initialized for session {self.session_id}")
            else:
                self._redis_available = False
                logger.warning("Redis unavailable, using in-memory fallback")

        except Exception as e:
            logger.error(f"Failed to initialize Redis: {e}")
            self._redis_available = False

        self._initialized = True
        return self._redis_available

    async def _load_from_redis(self) -> None:
        """Load existing messages from Redis into memory."""
        if not self._redis_store or not self.session_id:
            return

        try:
            messages = await self._redis_store.get_full_history(
                self.session_id,
                limit=self.config.short_term_capacity,
            )

            for msg in messages:
                # Store in parent's in-memory structure
                item = MemoryItem(
                    id=self._generate_id(),
                    content=msg.content,
                    memory_type=self.memory_type,
                    metadata={
                        "role": msg.role,
                        "timestamp": msg.timestamp,
                        **(msg.metadata or {}),
                    },
                    importance=0.5,
                    ttl=self.config.short_term_ttl,
                    session_id=self.session_id,
                )
                self._items[item.id] = item
                self._queue.append(item.id)

            logger.debug(f"Loaded {len(messages)} messages from Redis")

        except Exception as e:
            logger.error(f"Failed to load from Redis: {e}")

    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        role: str = "user",
        **kwargs,
    ) -> MemoryItem:
        """Store a message in memory and Redis.

        Args:
            content: Message content
            metadata: Additional metadata
            importance: Importance score
            role: Message role (user, assistant, system)
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        # Ensure initialized
        if not self._initialized:
            await self.initialize()

        # Store in parent (in-memory)
        item = await super().store(
            content=content,
            metadata=metadata,
            importance=importance,
            role=role,
            **kwargs,
        )

        # Persist to Redis
        if self._redis_available and self.session_id:
            try:
                await self._redis_store.add_message(
                    session_id=self.session_id,
                    role=role,
                    content=str(content),
                    metadata={
                        "importance": importance,
                        "item_id": item.id,
                        **(metadata or {}),
                    },
                )
            except Exception as e:
                logger.error(f"Failed to persist to Redis: {e}")

        return item

    async def add_message(
        self,
        role: str,
        content: str,
        **kwargs,
    ) -> MemoryItem:
        """Add a chat message.

        Args:
            role: Message role
            content: Message content
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.store(content, role=role, **kwargs)

    async def add_user_message(self, content: str, **kwargs) -> MemoryItem:
        """Add a user message."""
        return await self.add_message("user", content, **kwargs)

    async def add_assistant_message(self, content: str, **kwargs) -> MemoryItem:
        """Add an assistant message."""
        return await self.add_message("assistant", content, **kwargs)

    async def add_system_message(self, content: str, **kwargs) -> MemoryItem:
        """Add a system message."""
        return await self.add_message("system", content, importance=0.8, **kwargs)

    async def get_conversation_history(
        self,
        limit: Optional[int] = None,
        include_system: bool = True,
        from_redis: bool = False,
    ) -> List[Dict[str, str]]:
        """Get conversation history.

        Args:
            limit: Maximum messages to return
            include_system: Include system messages
            from_redis: Force load from Redis (bypass cache)

        Returns:
            List of message dicts with 'role' and 'content'
        """
        # Ensure initialized
        if not self._initialized:
            await self.initialize()

        # Load fresh from Redis if requested
        if from_redis and self._redis_available and self.session_id:
            try:
                messages = await self._redis_store.get_history(
                    self.session_id,
                    limit=limit or self.config.short_term_capacity,
                )
                if not include_system:
                    messages = [m for m in messages if m["role"] != "system"]
                return messages
            except Exception as e:
                logger.error(f"Failed to get from Redis: {e}")

        # Use in-memory (parent implementation)
        return await super().get_conversation_history(
            limit=limit,
            include_system=include_system,
        )

    async def clear(self) -> int:
        """Clear all messages from memory and Redis.

        Returns:
            Number of items cleared
        """
        count = await super().clear()

        if self._redis_available and self.session_id:
            try:
                await self._redis_store.clear_session(self.session_id)
            except Exception as e:
                logger.error(f"Failed to clear Redis: {e}")

        return count

    async def sync_from_redis(self) -> int:
        """Sync in-memory cache from Redis.

        Useful after reconnection or to refresh stale cache.

        Returns:
            Number of messages loaded
        """
        if not self._redis_available or not self.session_id:
            return 0

        # Clear in-memory
        await super().clear()

        # Reload from Redis
        await self._load_from_redis()

        return len(self._items)

    async def sync_to_redis(self) -> int:
        """Sync all in-memory messages to Redis.

        Useful for migration or backup.

        Returns:
            Number of messages synced
        """
        if not self._redis_available or not self.session_id:
            return 0

        count = 0
        for item_id in self._queue:
            item = self._items.get(item_id)
            if item:
                try:
                    role = item.metadata.get("role", "user")
                    await self._redis_store.add_message(
                        session_id=self.session_id,
                        role=role,
                        content=str(item.content),
                        metadata=item.metadata,
                    )
                    count += 1
                except Exception as e:
                    logger.warning(
                        "redis_sync_message_failed",
                        session_id=self.session_id,
                        item_id=item_id,
                        error=str(e),
                    )

        return count

    @property
    def is_redis_available(self) -> bool:
        """Check if Redis is available."""
        return self._redis_available

    async def get_session_info(self) -> Optional[Dict[str, Any]]:
        """Get session information from Redis.

        Returns:
            Session metadata or None
        """
        if not self._redis_available or not self.session_id:
            return None

        try:
            metadata = await self._redis_store.get_session_metadata(self.session_id)
            message_count = await self._redis_store.get_message_count(self.session_id)
            return {
                "session_id": self.session_id,
                "message_count": message_count,
                "in_memory_count": len(self._items),
                "redis_available": True,
                **(metadata or {}),
            }
        except Exception as e:
            logger.warning(
                "redis_get_session_info_failed",
                session_id=self.session_id,
                error=str(e),
            )
            return None

    async def extend_ttl(self, ttl: Optional[int] = None) -> bool:
        """Extend session TTL in Redis.

        Args:
            ttl: New TTL in seconds

        Returns:
            True if successful
        """
        if not self._redis_available or not self.session_id:
            return False

        try:
            return await self._redis_store.extend_session_ttl(self.session_id, ttl)
        except Exception as e:
            logger.warning(
                "redis_extend_ttl_failed",
                session_id=self.session_id,
                ttl=ttl,
                error=str(e),
            )
            return False
