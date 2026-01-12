"""Long-term Memory - Persistent knowledge storage.

Provides memory for storing important information that should persist
across sessions. Supports tag-based indexing, categories, and consolidation
from short-term memory.
"""

import logging
from typing import Any, Dict, List, Optional

from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
    MemoryStore,
)

logger = logging.getLogger(__name__)


class LongTermMemory(Memory):
    """Long-term memory for persistent knowledge.

    Stores important information that should persist across sessions.
    Supports consolidation from short-term memory based on importance.

    Features:
    - Tag-based indexing for fast retrieval
    - Category organization
    - Importance scoring with decay
    - Consolidation from short-term memory
    - Persistent storage support

    Example:
        memory = LongTermMemory(store=mongo_store)

        # Store with tags
        await memory.store(
            content="Python is a programming language",
            tags=["python", "programming"],
            category="facts",
            importance=0.8,
        )

        # Search by tag
        results = await memory.search_by_tag("python")

        # Consolidate from short-term
        await memory.consolidate(short_term_items)
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        store: Optional[MemoryStore] = None,
        agent_id: Optional[str] = None,
    ):
        """Initialize long-term memory.

        Args:
            config: Memory configuration
            store: Persistent storage backend
            agent_id: Agent identifier
        """
        super().__init__(config)
        self.store = store
        self.agent_id = agent_id
        self._index: Dict[str, List[str]] = {}  # tag -> item_ids

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.LONG_TERM

    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        tags: Optional[List[str]] = None,
        category: Optional[str] = None,
        **kwargs,
    ) -> MemoryItem:
        """Store a long-term memory.

        Args:
            content: Content to store
            metadata: Additional metadata
            importance: Importance score (0-1)
            tags: Tags for indexing
            category: Category for organization
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        item = MemoryItem(
            id=self._generate_id(),
            content=content,
            memory_type=self.memory_type,
            metadata={
                "category": category,
                **(metadata or {}),
            },
            importance=importance,
            agent_id=self.agent_id,
            tags=tags or [],
        )

        self._items[item.id] = item

        # Index by tags
        for tag in item.tags:
            if tag not in self._index:
                self._index[tag] = []
            self._index[tag].append(item.id)

        # Persist if store available
        if self.store:
            await self.store.save(item)

        logger.debug(f"Stored long-term memory: {item.id}")
        return item

    async def retrieve(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        tags: Optional[List[str]] = None,
        category: Optional[str] = None,
        min_importance: float = 0.0,
        **kwargs,
    ) -> List[MemoryItem]:
        """Retrieve long-term memories.

        Args:
            query: Text search query
            limit: Maximum items to return
            tags: Filter by tags
            category: Filter by category
            min_importance: Minimum importance threshold
            **kwargs: Additional filters

        Returns:
            List of MemoryItems
        """
        candidates = list(self._items.values())

        # Filter by tags
        if tags:
            tag_ids = set()
            for tag in tags:
                tag_ids.update(self._index.get(tag, []))
            candidates = [c for c in candidates if c.id in tag_ids]

        # Filter by category
        if category:
            candidates = [
                c for c in candidates
                if c.metadata.get("category") == category
            ]

        # Filter by importance
        candidates = [c for c in candidates if c.importance >= min_importance]

        # Filter by query
        if query:
            query_lower = query.lower()
            candidates = [
                c for c in candidates
                if query_lower in str(c.content).lower()
            ]

        # Sort by importance and recency
        candidates.sort(
            key=lambda x: (x.importance, x.accessed_at),
            reverse=True,
        )

        # Touch and return
        results = candidates[:limit]
        for item in results:
            item.touch()

        return results

    async def forget(self, item_id: str) -> bool:
        """Remove a long-term memory.

        Args:
            item_id: ID of item to remove

        Returns:
            True if removed
        """
        item = self._items.get(item_id)
        if not item:
            return False

        # Remove from index
        for tag in item.tags:
            if tag in self._index:
                self._index[tag] = [
                    i for i in self._index[tag] if i != item_id
                ]

        del self._items[item_id]

        # Remove from persistent store
        if self.store:
            await self.store.delete(item_id)

        return True

    async def consolidate(
        self,
        items: List[MemoryItem],
        min_importance: float = 0.7,
    ) -> List[MemoryItem]:
        """Consolidate items from short-term to long-term memory.

        Args:
            items: Items to consider for consolidation
            min_importance: Minimum importance threshold

        Returns:
            List of consolidated items
        """
        consolidated = []

        for item in items:
            if item.importance >= min_importance:
                # Store in long-term memory
                new_item = await self.store(
                    content=item.content,
                    metadata={
                        **item.metadata,
                        "consolidated_from": item.id,
                        "original_type": item.memory_type.value,
                    },
                    importance=item.importance,
                    tags=item.tags,
                )
                consolidated.append(new_item)
                logger.info(f"Consolidated memory: {item.id} -> {new_item.id}")

        return consolidated

    async def search_by_tag(self, tag: str, limit: int = 10) -> List[MemoryItem]:
        """Search memories by tag.

        Args:
            tag: Tag to search
            limit: Maximum results

        Returns:
            List of MemoryItems
        """
        return await self.retrieve(tags=[tag], limit=limit)

    async def search_by_category(
        self,
        category: str,
        limit: int = 10,
    ) -> List[MemoryItem]:
        """Search memories by category.

        Args:
            category: Category to search
            limit: Maximum results

        Returns:
            List of MemoryItems
        """
        return await self.retrieve(category=category, limit=limit)

    async def get_categories(self) -> List[str]:
        """Get all categories.

        Returns:
            List of category names
        """
        categories = set()
        for item in self._items.values():
            cat = item.metadata.get("category")
            if cat:
                categories.add(cat)
        return list(categories)

    async def get_tags(self) -> List[str]:
        """Get all tags.

        Returns:
            List of tag names
        """
        return list(self._index.keys())

    async def update_importance(
        self,
        item_id: str,
        importance: float,
    ) -> bool:
        """Update item importance.

        Args:
            item_id: Item ID
            importance: New importance value (0-1)

        Returns:
            True if updated
        """
        item = self._items.get(item_id)
        if not item:
            return False

        item.importance = max(0.0, min(1.0, importance))

        if self.store:
            await self.store.save(item)

        return True

    async def boost_importance(self, item_id: str, boost: float = 0.1) -> bool:
        """Boost item importance.

        Args:
            item_id: Item ID
            boost: Amount to boost (default 0.1)

        Returns:
            True if updated
        """
        item = self._items.get(item_id)
        if not item:
            return False

        return await self.update_importance(
            item_id,
            item.importance + boost,
        )

    async def decay_importance(self, decay_rate: float = 0.01) -> None:
        """Apply importance decay to all items.

        Gradually reduces importance of all items to simulate
        natural forgetting over time.

        Args:
            decay_rate: Decay rate per call (default 0.01)
        """
        for item in self._items.values():
            item.importance = max(0.0, item.importance - decay_rate)

            if self.store:
                await self.store.save(item)

    async def load_from_store(self, limit: int = 1000) -> int:
        """Load memories from persistent store.

        Args:
            limit: Maximum items to load

        Returns:
            Number of items loaded
        """
        if not self.store:
            return 0

        items = await self.store.search(
            {"memory_type": self.memory_type.value},
            limit=limit,
        )

        for item in items:
            self._items[item.id] = item
            for tag in item.tags:
                if tag not in self._index:
                    self._index[tag] = []
                self._index[tag].append(item.id)

        logger.info(f"Loaded {len(items)} items from store")
        return len(items)

    async def add_tag(self, item_id: str, tag: str) -> bool:
        """Add a tag to an item.

        Args:
            item_id: Item ID
            tag: Tag to add

        Returns:
            True if added
        """
        item = self._items.get(item_id)
        if not item:
            return False

        if tag not in item.tags:
            item.tags.append(tag)
            if tag not in self._index:
                self._index[tag] = []
            self._index[tag].append(item_id)

            if self.store:
                await self.store.save(item)

        return True

    async def remove_tag(self, item_id: str, tag: str) -> bool:
        """Remove a tag from an item.

        Args:
            item_id: Item ID
            tag: Tag to remove

        Returns:
            True if removed
        """
        item = self._items.get(item_id)
        if not item:
            return False

        if tag in item.tags:
            item.tags.remove(tag)
            if tag in self._index:
                self._index[tag] = [i for i in self._index[tag] if i != item_id]

            if self.store:
                await self.store.save(item)

        return True
