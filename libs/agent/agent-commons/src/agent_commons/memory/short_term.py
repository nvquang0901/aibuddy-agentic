"""Short-term Memory - Conversation context and recent messages.

Provides memory for maintaining conversation history with:
- Sliding window for message capacity
- Automatic expiration (TTL)
- Role-based filtering (user, assistant, system)
- Context variables for session state
"""

import logging
from collections import deque
from typing import Any, Dict, List, Optional

from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
)

logger = logging.getLogger(__name__)


class ShortTermMemory(Memory):
    """Short-term memory for conversation context.

    Stores recent messages and context with automatic expiration.
    Uses a sliding window approach to maintain conversation history.

    Example:
        memory = ShortTermMemory(session_id="user-123")

        # Add messages
        await memory.add_user_message("Hello!")
        await memory.add_assistant_message("Hi there!")

        # Get conversation history
        history = await memory.get_conversation_history()
        # [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there!"}]
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        session_id: Optional[str] = None,
    ):
        """Initialize short-term memory.

        Args:
            config: Memory configuration
            session_id: Session identifier
        """
        super().__init__(config)
        self.session_id = session_id
        self._queue: deque = deque(maxlen=self.config.short_term_capacity)
        self._context: Dict[str, Any] = {}

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.SHORT_TERM

    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        role: str = "user",
        **kwargs,
    ) -> MemoryItem:
        """Store a message in short-term memory.

        Args:
            content: Message content
            metadata: Additional metadata
            importance: Importance score
            role: Message role (user, assistant, system)
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        item = MemoryItem(
            id=self._generate_id(),
            content=content,
            memory_type=self.memory_type,
            metadata={
                "role": role,
                **(metadata or {}),
            },
            importance=importance,
            ttl=self.config.short_term_ttl,
            session_id=self.session_id,
        )

        self._items[item.id] = item
        self._queue.append(item.id)

        logger.debug(f"Stored short-term memory: {item.id} (role={role})")
        return item

    async def retrieve(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        role: Optional[str] = None,
        **kwargs,
    ) -> List[MemoryItem]:
        """Retrieve recent messages.

        Args:
            query: Optional text to filter by
            limit: Maximum items to return
            role: Filter by role
            **kwargs: Additional filters

        Returns:
            List of MemoryItems (oldest first)
        """
        items = []
        for item_id in list(self._queue)[-limit:]:
            item = self._items.get(item_id)
            if not item or item.is_expired():
                continue

            # Apply filters
            if role and item.metadata.get("role") != role:
                continue

            if query and query.lower() not in str(item.content).lower():
                continue

            item.touch()
            items.append(item)

        return items

    async def forget(self, item_id: str) -> bool:
        """Remove a specific message.

        Args:
            item_id: ID of item to remove

        Returns:
            True if removed
        """
        if item_id in self._items:
            del self._items[item_id]
            if item_id in self._queue:
                self._queue.remove(item_id)
            return True
        return False

    # ============================================
    # Conversation Methods
    # ============================================

    async def add_message(
        self,
        role: str,
        content: str,
        **kwargs,
    ) -> MemoryItem:
        """Add a chat message.

        Args:
            role: Message role (user, assistant, system)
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
        """Add a system message with higher importance."""
        return await self.add_message("system", content, importance=0.8, **kwargs)

    async def get_conversation_history(
        self,
        limit: Optional[int] = None,
        include_system: bool = True,
    ) -> List[Dict[str, str]]:
        """Get conversation history in chat format.

        Args:
            limit: Maximum messages to return
            include_system: Include system messages

        Returns:
            List of message dicts with 'role' and 'content'
        """
        items = await self.retrieve(limit=limit or self.config.short_term_capacity)

        messages = []
        for item in items:
            role = item.metadata.get("role", "user")
            if not include_system and role == "system":
                continue

            messages.append({
                "role": role,
                "content": str(item.content),
            })

        return messages

    async def get_last_n_messages(self, n: int = 5) -> List[Dict[str, str]]:
        """Get the last N messages.

        Args:
            n: Number of messages

        Returns:
            List of message dicts
        """
        return await self.get_conversation_history(limit=n)

    # ============================================
    # Context Methods
    # ============================================

    def set_context(self, key: str, value: Any) -> None:
        """Set a context variable.

        Args:
            key: Context key
            value: Context value
        """
        self._context[key] = value

    def get_context(self, key: str, default: Any = None) -> Any:
        """Get a context variable.

        Args:
            key: Context key
            default: Default value

        Returns:
            The context value
        """
        return self._context.get(key, default)

    def get_all_context(self) -> Dict[str, Any]:
        """Get all context variables."""
        return self._context.copy()

    def clear_context(self) -> None:
        """Clear all context variables."""
        self._context.clear()

    # ============================================
    # Utility Methods
    # ============================================

    async def get_token_count(self) -> int:
        """Estimate token count of conversation history.

        Returns:
            Estimated token count (~4 chars per token)
        """
        history = await self.get_conversation_history()
        total_chars = sum(len(m["content"]) for m in history)
        return total_chars // 4

    async def clear(self) -> int:
        """Clear all messages and context."""
        count = await super().clear()
        self._queue.clear()
        self._context.clear()
        return count

    async def summarize(self, llm=None) -> Optional[str]:
        """Summarize conversation history using LLM.

        Args:
            llm: LLM client for summarization (must have generate() method)

        Returns:
            Summary string or None if no LLM or empty history
        """
        if not llm:
            return None

        history = await self.get_conversation_history()
        if not history:
            return None

        # Format history for summarization
        text = "\n".join([
            f"{m['role']}: {m['content']}"
            for m in history
        ])

        prompt = f"""Summarize this conversation concisely:

{text}

Summary:"""

        try:
            result = await llm.generate([{"role": "user", "content": prompt}])
            return result.content.strip()
        except Exception as e:
            logger.error(f"Failed to summarize: {e}")
            return None
