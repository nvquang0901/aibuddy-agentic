"""Semantic Memory - Facts and embeddings for similarity search.

Provides memory for storing facts and knowledge with vector embeddings
for semantic similarity search.
"""

import logging
import math
from typing import Any, Dict, List, Optional

from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
)

logger = logging.getLogger(__name__)


class SemanticMemory(Memory):
    """Semantic memory for facts with embedding-based retrieval.

    Stores facts and knowledge with vector embeddings for
    semantic similarity search. Supports vector databases
    for scalable storage.

    Features:
    - Vector embeddings for semantic search
    - Cosine similarity matching
    - Fact types: fact, definition, rule
    - Integration with vector databases

    Example:
        memory = SemanticMemory(
            embedding_client=openai_embeddings,
            vector_store=qdrant_store,
        )

        # Add facts
        await memory.add_fact("Python is a programming language")
        await memory.add_definition("Variable", "A named storage location")
        await memory.add_rule("Always validate user input")

        # Semantic search
        results = await memory.semantic_search("what is Python?")

        # Find related facts
        related = await memory.find_related(fact_id)
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        embedding_client=None,
        vector_store=None,
        agent_id: Optional[str] = None,
    ):
        """Initialize semantic memory.

        Args:
            config: Memory configuration
            embedding_client: Client for generating embeddings (must have embed() method)
            vector_store: Vector database for similarity search
            agent_id: Agent identifier
        """
        super().__init__(config)
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.agent_id = agent_id
        self._embeddings: Dict[str, List[float]] = {}

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.SEMANTIC

    async def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding for text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector or None
        """
        if not self.embedding_client:
            return None

        try:
            embedding = await self.embedding_client.embed(text)
            return embedding
        except Exception as e:
            logger.error(f"Failed to get embedding: {e}")
            return None

    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        fact_type: str = "fact",
        source: Optional[str] = None,
        **kwargs,
    ) -> MemoryItem:
        """Store a semantic memory with embedding.

        Args:
            content: Fact content (string or structured)
            metadata: Additional metadata
            importance: Importance score
            fact_type: Type of fact (fact, definition, rule, etc.)
            source: Source of the information
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        # Convert content to string for embedding
        text_content = str(content)

        # Generate embedding
        embedding = await self._get_embedding(text_content)

        item = MemoryItem(
            id=self._generate_id(),
            content=content,
            memory_type=self.memory_type,
            metadata={
                "fact_type": fact_type,
                "source": source,
                "text_length": len(text_content),
                **(metadata or {}),
            },
            importance=importance,
            embedding=embedding,
            agent_id=self.agent_id,
        )

        self._items[item.id] = item
        if embedding:
            self._embeddings[item.id] = embedding

        # Store in vector database if available
        if self.vector_store and embedding:
            try:
                await self.vector_store.upsert(
                    id=item.id,
                    vector=embedding,
                    metadata={
                        "content": text_content[:1000],  # Truncate for storage
                        "importance": importance,
                        "fact_type": fact_type,
                    },
                )
            except Exception as e:
                logger.warning(f"Failed to store in vector DB: {e}")

        logger.debug(f"Stored semantic memory: {item.id} (type={fact_type})")
        return item

    async def retrieve(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        fact_type: Optional[str] = None,
        min_similarity: float = 0.0,
        **kwargs,
    ) -> List[MemoryItem]:
        """Retrieve semantic memories.

        Args:
            query: Search query (semantic search if embedding available)
            limit: Maximum items
            fact_type: Filter by fact type
            min_similarity: Minimum similarity score
            **kwargs: Additional filters

        Returns:
            List of MemoryItems
        """
        if query and self.embedding_client:
            # Semantic search
            return await self.semantic_search(
                query,
                limit=limit,
                min_similarity=min_similarity,
                fact_type=fact_type,
            )

        # Fallback to text search
        candidates = list(self._items.values())

        if fact_type:
            candidates = [
                c for c in candidates
                if c.metadata.get("fact_type") == fact_type
            ]

        if query:
            query_lower = query.lower()
            candidates = [
                c for c in candidates
                if query_lower in str(c.content).lower()
            ]

        # Sort by importance
        candidates.sort(key=lambda x: x.importance, reverse=True)

        return candidates[:limit]

    async def forget(self, item_id: str) -> bool:
        """Remove a semantic memory.

        Args:
            item_id: ID of item to remove

        Returns:
            True if removed
        """
        if item_id not in self._items:
            return False

        del self._items[item_id]
        if item_id in self._embeddings:
            del self._embeddings[item_id]

        # Remove from vector store
        if self.vector_store:
            try:
                await self.vector_store.delete(item_id)
            except Exception as e:
                logger.warning(f"Failed to delete from vector DB: {e}")

        return True

    async def semantic_search(
        self,
        query: str,
        limit: int = 10,
        min_similarity: float = 0.0,
        fact_type: Optional[str] = None,
    ) -> List[MemoryItem]:
        """Search memories by semantic similarity.

        Args:
            query: Search query
            limit: Maximum results
            min_similarity: Minimum similarity threshold
            fact_type: Filter by fact type

        Returns:
            List of MemoryItems sorted by similarity
        """
        query_embedding = await self._get_embedding(query)
        if not query_embedding:
            return await self.retrieve(query=query, limit=limit)

        # Use vector store if available
        if self.vector_store:
            try:
                filter_dict = {"fact_type": fact_type} if fact_type else None
                results = await self.vector_store.search(
                    vector=query_embedding,
                    limit=limit * 2,  # Get more to filter
                    filter=filter_dict,
                )

                items = []
                for result in results:
                    if result.score < min_similarity:
                        continue
                    item = self._items.get(result.id)
                    if item:
                        item.metadata["similarity_score"] = result.score
                        items.append(item)

                return items[:limit]

            except Exception as e:
                logger.warning(f"Vector search failed: {e}")

        # Fallback to in-memory similarity search
        scored = []
        for item_id, embedding in self._embeddings.items():
            item = self._items.get(item_id)
            if not item:
                continue

            if fact_type and item.metadata.get("fact_type") != fact_type:
                continue

            similarity = self._cosine_similarity(query_embedding, embedding)
            if similarity >= min_similarity:
                item.metadata["similarity_score"] = similarity
                scored.append((item, similarity))

        # Sort by similarity
        scored.sort(key=lambda x: x[1], reverse=True)

        return [item for item, _ in scored[:limit]]

    def _cosine_similarity(
        self,
        vec1: List[float],
        vec2: List[float],
    ) -> float:
        """Calculate cosine similarity between two vectors.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Similarity score (0-1)
        """
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    async def find_related(
        self,
        item_id: str,
        limit: int = 5,
    ) -> List[MemoryItem]:
        """Find memories related to a specific item.

        Args:
            item_id: Reference item ID
            limit: Maximum results

        Returns:
            List of related MemoryItems
        """
        item = self._items.get(item_id)
        if not item:
            return []

        embedding = self._embeddings.get(item_id)
        if not embedding:
            return []

        # Search by embedding similarity
        scored = []
        for other_id, other_embedding in self._embeddings.items():
            if other_id == item_id:
                continue

            other_item = self._items.get(other_id)
            if not other_item:
                continue

            similarity = self._cosine_similarity(embedding, other_embedding)
            if similarity > self.config.similarity_threshold:
                other_item.metadata["similarity_score"] = similarity
                scored.append((other_item, similarity))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [item for item, _ in scored[:limit]]

    # ============================================
    # Fact Management Helpers
    # ============================================

    async def add_fact(
        self,
        fact: str,
        source: Optional[str] = None,
        importance: float = 0.5,
        **kwargs,
    ) -> MemoryItem:
        """Add a fact to semantic memory.

        Args:
            fact: The fact content
            source: Source of the fact
            importance: Importance score

        Returns:
            The stored MemoryItem
        """
        return await self.store(
            content=fact,
            fact_type="fact",
            source=source,
            importance=importance,
            **kwargs,
        )

    async def add_definition(
        self,
        term: str,
        definition: str,
        source: Optional[str] = None,
        **kwargs,
    ) -> MemoryItem:
        """Add a definition to semantic memory.

        Args:
            term: The term being defined
            definition: The definition
            source: Source of the definition

        Returns:
            The stored MemoryItem
        """
        return await self.store(
            content={"term": term, "definition": definition},
            fact_type="definition",
            source=source,
            importance=0.6,
            metadata={"term": term},
            **kwargs,
        )

    async def add_rule(
        self,
        rule: str,
        context: Optional[str] = None,
        source: Optional[str] = None,
        **kwargs,
    ) -> MemoryItem:
        """Add a rule to semantic memory.

        Args:
            rule: The rule content
            context: Context where rule applies
            source: Source of the rule

        Returns:
            The stored MemoryItem
        """
        return await self.store(
            content=rule,
            fact_type="rule",
            source=source,
            importance=0.7,
            metadata={"context": context},
            **kwargs,
        )

    async def query_facts(
        self,
        query: str,
        limit: int = 5,
    ) -> List[MemoryItem]:
        """Query for relevant facts.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of relevant facts
        """
        return await self.semantic_search(
            query,
            limit=limit,
            fact_type="fact",
        )

    async def get_definition(self, term: str) -> Optional[MemoryItem]:
        """Get definition for a term.

        Args:
            term: Term to look up

        Returns:
            The definition MemoryItem or None
        """
        results = await self.semantic_search(
            term,
            limit=1,
            fact_type="definition",
            min_similarity=0.8,
        )

        return results[0] if results else None

    async def get_rules(
        self,
        context: Optional[str] = None,
        limit: int = 10,
    ) -> List[MemoryItem]:
        """Get rules, optionally filtered by context.

        Args:
            context: Optional context to filter by
            limit: Maximum results

        Returns:
            List of rule MemoryItems
        """
        if context:
            return await self.semantic_search(
                context,
                limit=limit,
                fact_type="rule",
            )
        return await self.retrieve(fact_type="rule", limit=limit)

    # ============================================
    # Statistics
    # ============================================

    async def get_statistics(self) -> Dict[str, Any]:
        """Get semantic memory statistics.

        Returns:
            Statistics dict
        """
        fact_types: Dict[str, int] = {}
        for item in self._items.values():
            ft = item.metadata.get("fact_type", "unknown")
            fact_types[ft] = fact_types.get(ft, 0) + 1

        return {
            "total_items": len(self._items),
            "items_with_embeddings": len(self._embeddings),
            "fact_types": fact_types,
            "has_vector_store": self.vector_store is not None,
            "has_embedding_client": self.embedding_client is not None,
        }
