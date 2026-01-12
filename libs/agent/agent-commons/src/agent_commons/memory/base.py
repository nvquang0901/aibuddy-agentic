"""Base classes for Memory Management.

Provides core abstractions for agent memory systems including:
- MemoryType: Enum for different memory categories
- MemoryItem: Data class for individual memory items
- MemoryConfig: Configuration for memory systems
- Memory: Abstract base class for memory implementations
"""

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MemoryType(str, Enum):
    """Types of memory systems."""

    SHORT_TERM = "short_term"      # Conversation context, recent messages
    WORKING = "working"            # Current task state, variables
    LONG_TERM = "long_term"        # Persistent knowledge
    EPISODIC = "episodic"          # Past events and sessions
    SEMANTIC = "semantic"          # Facts and embeddings
    PROCEDURAL = "procedural"      # Learned procedures/skills


@dataclass
class MemoryItem:
    """A single memory item with metadata."""

    id: str
    content: Any
    memory_type: MemoryType
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    accessed_at: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    importance: float = 0.5  # 0.0 - 1.0
    embedding: Optional[List[float]] = None  # Vector embedding for semantic search
    ttl: Optional[int] = None  # Time to live in seconds
    session_id: Optional[str] = None
    agent_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)

    def touch(self) -> None:
        """Update access time and count."""
        self.accessed_at = datetime.now()
        self.access_count += 1

    def is_expired(self) -> bool:
        """Check if memory has expired based on TTL."""
        if self.ttl is None:
            return False
        elapsed = (datetime.now() - self.created_at).total_seconds()
        return elapsed > self.ttl

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type.value,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "accessed_at": self.accessed_at.isoformat(),
            "access_count": self.access_count,
            "importance": self.importance,
            "embedding": self.embedding,
            "ttl": self.ttl,
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryItem":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            content=data["content"],
            memory_type=MemoryType(data["memory_type"]),
            metadata=data.get("metadata", {}),
            created_at=datetime.fromisoformat(data["created_at"]),
            accessed_at=datetime.fromisoformat(data.get("accessed_at", data["created_at"])),
            access_count=data.get("access_count", 0),
            importance=data.get("importance", 0.5),
            embedding=data.get("embedding"),
            ttl=data.get("ttl"),
            session_id=data.get("session_id"),
            agent_id=data.get("agent_id"),
            tags=data.get("tags", []),
        )


@dataclass
class MemoryConfig:
    """Configuration for memory systems."""

    # Short-term memory
    short_term_capacity: int = 20  # Max messages to keep
    short_term_ttl: int = 3600  # 1 hour default

    # Working memory
    working_memory_capacity: int = 50

    # Long-term memory
    consolidation_threshold: float = 0.7  # Importance threshold

    # Semantic memory
    embedding_model: str = "text-embedding-ada-002"
    similarity_threshold: float = 0.8

    # General
    cleanup_interval: int = 300  # 5 minutes
    max_retrieval_results: int = 10


class Memory(ABC):
    """Abstract base class for memory systems.

    Provides the core interface that all memory implementations must follow.
    Subclasses should implement store, retrieve, and forget methods.
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        """Initialize memory.

        Args:
            config: Memory configuration
        """
        self.config = config or MemoryConfig()
        self._items: Dict[str, MemoryItem] = {}

    @property
    @abstractmethod
    def memory_type(self) -> MemoryType:
        """Get the type of this memory."""
        pass

    @abstractmethod
    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        **kwargs,
    ) -> MemoryItem:
        """Store a memory item.

        Args:
            content: The content to store
            metadata: Additional metadata
            importance: Importance score (0-1)
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        pass

    @abstractmethod
    async def retrieve(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        **kwargs,
    ) -> List[MemoryItem]:
        """Retrieve memory items.

        Args:
            query: Optional search query
            limit: Maximum items to return
            **kwargs: Additional filters

        Returns:
            List of matching MemoryItems
        """
        pass

    @abstractmethod
    async def forget(self, item_id: str) -> bool:
        """Remove a memory item.

        Args:
            item_id: ID of item to remove

        Returns:
            True if removed, False if not found
        """
        pass

    async def get(self, item_id: str) -> Optional[MemoryItem]:
        """Get a specific memory item by ID.

        Args:
            item_id: The item ID

        Returns:
            The MemoryItem or None
        """
        item = self._items.get(item_id)
        if item:
            item.touch()
        return item

    async def clear(self) -> int:
        """Clear all memory items.

        Returns:
            Number of items cleared
        """
        count = len(self._items)
        self._items.clear()
        return count

    async def count(self) -> int:
        """Get the number of items in memory.

        Returns:
            Item count
        """
        return len(self._items)

    async def cleanup_expired(self) -> int:
        """Remove expired items.

        Returns:
            Number of items removed
        """
        expired = [
            item_id for item_id, item in self._items.items()
            if item.is_expired()
        ]
        for item_id in expired:
            del self._items[item_id]
        return len(expired)

    def _generate_id(self) -> str:
        """Generate a unique ID."""
        return str(uuid.uuid4())[:12]


class MemoryStore(ABC):
    """Abstract base for persistent memory storage.

    Provides interface for saving/loading memory items to persistent storage
    like MongoDB, Redis, or file system.

    Example:
        class RedisMemoryStore(MemoryStore):
            async def save(self, item):
                await self.redis.set(item.id, item.to_dict())
    """

    @abstractmethod
    async def save(self, item: MemoryItem) -> bool:
        """Save item to persistent storage.

        Args:
            item: MemoryItem to save

        Returns:
            True if saved successfully
        """
        pass

    @abstractmethod
    async def load(self, item_id: str) -> Optional[MemoryItem]:
        """Load item from persistent storage.

        Args:
            item_id: ID of item to load

        Returns:
            MemoryItem or None if not found
        """
        pass

    @abstractmethod
    async def delete(self, item_id: str) -> bool:
        """Delete item from persistent storage.

        Args:
            item_id: ID of item to delete

        Returns:
            True if deleted successfully
        """
        pass

    @abstractmethod
    async def search(
        self,
        query: Dict[str, Any],
        limit: int = 10,
    ) -> List[MemoryItem]:
        """Search for items in storage.

        Args:
            query: Search query (MongoDB-style filter)
            limit: Maximum items to return

        Returns:
            List of matching MemoryItems
        """
        pass


class MongoMemoryStore(MemoryStore):
    """MongoDB-based memory storage.

    Provides persistent storage using MongoDB for long-term memory,
    episodic memory, and semantic memory items.

    Example:
        store = MongoMemoryStore("memories", database=db)
        await store.save(item)
        loaded = await store.load(item.id)
    """

    def __init__(self, collection: str, database=None):
        """Initialize MongoDB store.

        Args:
            collection: MongoDB collection name
            database: Optional database connection
        """
        self.collection_name = collection
        self.database = database
        self._collection = None

    async def _get_collection(self):
        """Get the MongoDB collection."""
        if self._collection is None and self.database:
            # database is already the db object (AsyncIOMotorDatabase)
            self._collection = self.database[self.collection_name]
        return self._collection

    async def save(self, item: MemoryItem) -> bool:
        """Save to MongoDB."""
        collection = await self._get_collection()
        if not collection:
            return False

        try:
            data = item.to_dict()
            await collection.update_one(
                {"id": item.id},
                {"$set": data},
                upsert=True,
            )
            return True
        except Exception as e:
            logger.error(f"Failed to save memory: {e}")
            return False

    async def load(self, item_id: str) -> Optional[MemoryItem]:
        """Load from MongoDB."""
        collection = await self._get_collection()
        if not collection:
            return None

        try:
            data = await collection.find_one({"id": item_id})
            if data:
                return MemoryItem.from_dict(data)
            return None
        except Exception as e:
            logger.error(f"Failed to load memory: {e}")
            return None

    async def delete(self, item_id: str) -> bool:
        """Delete from MongoDB."""
        collection = await self._get_collection()
        if not collection:
            return False

        try:
            result = await collection.delete_one({"id": item_id})
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Failed to delete memory: {e}")
            return False

    async def search(
        self,
        query: Dict[str, Any],
        limit: int = 10,
    ) -> List[MemoryItem]:
        """Search MongoDB."""
        collection = await self._get_collection()
        if not collection:
            return []

        try:
            cursor = collection.find(query).limit(limit)
            items = []
            async for doc in cursor:
                items.append(MemoryItem.from_dict(doc))
            return items
        except Exception as e:
            logger.error(f"Failed to search memory: {e}")
            return []
