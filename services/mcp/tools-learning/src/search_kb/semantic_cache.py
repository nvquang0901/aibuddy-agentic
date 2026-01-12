"""
Semantic Cache Module for Search Results

Provides semantic-aware caching for search queries:
- Cache search results by query embedding similarity
- Configurable similarity threshold
- TTL-based expiration
- Memory and Redis backends
"""
import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from collections import OrderedDict
import structlog

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from .config import SearchKBConfig, get_config

logger = structlog.get_logger(__name__)


@dataclass
class CacheEntry:
    """Represents a cached search result."""
    query: str
    query_embedding: Optional[List[float]]
    results: List[Dict[str, Any]]
    created_at: float
    ttl: float
    hits: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if entry is expired."""
        return time.time() - self.created_at > self.ttl

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "results_count": len(self.results),
            "created_at": self.created_at,
            "ttl": self.ttl,
            "hits": self.hits,
            "is_expired": self.is_expired,
        }


class SemanticCache:
    """
    Semantic-aware cache for search results.

    Uses embedding similarity to find cached results for semantically
    similar queries, not just exact matches.

    Features:
    - Cosine similarity matching
    - Configurable similarity threshold
    - LRU eviction when full
    - Async support for embedding lookup
    """

    def __init__(
        self,
        config: Optional[SearchKBConfig] = None,
        max_size: int = 1000,
        similarity_threshold: float = 0.95,
        default_ttl: float = 3600.0  # 1 hour
    ):
        """
        Initialize SemanticCache.

        Args:
            config: SearchKBConfig instance
            max_size: Maximum number of entries
            similarity_threshold: Minimum cosine similarity for cache hit
            default_ttl: Default TTL in seconds
        """
        self.config = config or get_config()
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl

        # Use OrderedDict for LRU behavior
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._embedding_index: Dict[str, List[float]] = {}  # query_hash -> embedding
        self._lock = asyncio.Lock()

        # Stats
        self._hits = 0
        self._misses = 0
        self._semantic_hits = 0

        # Background cleanup task
        self._cleanup_task: Optional[asyncio.Task] = None
        self._cleanup_interval = 60.0  # seconds
        self._running = False

    def _hash_query(self, query: str) -> str:
        """Generate hash for query."""
        return hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]

    def _cosine_similarity(
        self,
        vec1: List[float],
        vec2: List[float]
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        if not NUMPY_AVAILABLE:
            # Fallback to manual calculation
            dot = sum(a * b for a, b in zip(vec1, vec2))
            norm1 = sum(a * a for a in vec1) ** 0.5
            norm2 = sum(b * b for b in vec2) ** 0.5
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return dot / (norm1 * norm2)

        v1 = np.array(vec1)
        v2 = np.array(vec2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    async def get(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get cached results for query.

        First checks for exact match, then semantic match if embedding provided.

        Args:
            query: Search query
            query_embedding: Optional query embedding for semantic matching

        Returns:
            Cached results or None
        """
        async with self._lock:
            query_hash = self._hash_query(query)

            # Check exact match first
            if query_hash in self._cache:
                entry = self._cache[query_hash]
                if not entry.is_expired:
                    entry.hits += 1
                    self._hits += 1
                    # Move to end (most recently used)
                    self._cache.move_to_end(query_hash)
                    logger.debug(
                        "cache_hit_exact",
                        query=query[:50],
                        hits=entry.hits
                    )
                    return entry.results
                else:
                    # Remove expired entry
                    del self._cache[query_hash]
                    if query_hash in self._embedding_index:
                        del self._embedding_index[query_hash]

            # Check semantic match if embedding provided
            if query_embedding is not None:
                result = await self._semantic_lookup(query_embedding)
                if result is not None:
                    self._semantic_hits += 1
                    self._hits += 1
                    return result

            self._misses += 1
            return None

    async def _semantic_lookup(
        self,
        query_embedding: List[float]
    ) -> Optional[List[Dict[str, Any]]]:
        """Find semantically similar cached query."""
        best_match: Optional[CacheEntry] = None
        best_similarity = 0.0
        best_hash = None

        for query_hash, cached_embedding in self._embedding_index.items():
            if query_hash not in self._cache:
                continue

            entry = self._cache[query_hash]
            if entry.is_expired:
                continue

            similarity = self._cosine_similarity(query_embedding, cached_embedding)
            if similarity > best_similarity and similarity >= self.similarity_threshold:
                best_similarity = similarity
                best_match = entry
                best_hash = query_hash

        if best_match is not None:
            best_match.hits += 1
            self._cache.move_to_end(best_hash)
            logger.debug(
                "cache_hit_semantic",
                original_query=best_match.query[:50],
                similarity=f"{best_similarity:.3f}"
            )
            return best_match.results

        return None

    async def set(
        self,
        query: str,
        results: List[Dict[str, Any]],
        query_embedding: Optional[List[float]] = None,
        ttl: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Cache search results.

        Args:
            query: Search query
            results: Search results to cache
            query_embedding: Query embedding for semantic matching
            ttl: Time to live in seconds
            metadata: Additional metadata
        """
        async with self._lock:
            # Evict if at capacity
            while len(self._cache) >= self.max_size:
                oldest_key, _ = self._cache.popitem(last=False)
                if oldest_key in self._embedding_index:
                    del self._embedding_index[oldest_key]

            query_hash = self._hash_query(query)

            entry = CacheEntry(
                query=query,
                query_embedding=query_embedding,
                results=results,
                created_at=time.time(),
                ttl=ttl or self.default_ttl,
                metadata=metadata or {}
            )

            self._cache[query_hash] = entry

            if query_embedding is not None:
                self._embedding_index[query_hash] = query_embedding

            logger.debug(
                "cache_set",
                query=query[:50],
                results_count=len(results),
                has_embedding=query_embedding is not None
            )

    async def invalidate(self, query: str):
        """Invalidate cache entry for query."""
        async with self._lock:
            query_hash = self._hash_query(query)
            if query_hash in self._cache:
                del self._cache[query_hash]
            if query_hash in self._embedding_index:
                del self._embedding_index[query_hash]

    async def clear(self):
        """Clear all cache entries."""
        async with self._lock:
            self._cache.clear()
            self._embedding_index.clear()
            self._hits = 0
            self._misses = 0
            self._semantic_hits = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_requests = self._hits + self._misses
        hit_rate = self._hits / total_requests if total_requests > 0 else 0.0

        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "semantic_hits": self._semantic_hits,
            "hit_rate": hit_rate,
            "similarity_threshold": self.similarity_threshold,
            "indexed_embeddings": len(self._embedding_index),
        }

    async def cleanup_expired(self):
        """Remove expired entries."""
        async with self._lock:
            expired = [
                key for key, entry in self._cache.items()
                if entry.is_expired
            ]
            for key in expired:
                del self._cache[key]
                if key in self._embedding_index:
                    del self._embedding_index[key]

            if expired:
                logger.info("cache_cleanup", removed=len(expired))

    async def start_cleanup_loop(self, interval: Optional[float] = None):
        """
        Start background cleanup loop.

        Args:
            interval: Cleanup interval in seconds (default: 60)
        """
        if self._running:
            return

        if interval is not None:
            self._cleanup_interval = interval

        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("cache_cleanup_started", interval=self._cleanup_interval)

    async def _cleanup_loop(self):
        """Background loop to clean up expired entries."""
        while self._running:
            try:
                await asyncio.sleep(self._cleanup_interval)
                if self._running:
                    await self.cleanup_expired()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("cache_cleanup_error", error=str(e))

    async def close(self):
        """Stop cleanup loop and clear cache."""
        self._running = False
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
        await self.clear()
        logger.info("semantic_cache_closed")


class SearchResultCache:
    """
    High-level cache wrapper for search operations.

    Provides convenient methods for caching search results
    with automatic embedding integration.
    """

    def __init__(
        self,
        embedding_service: Optional[Any] = None,
        config: Optional[SearchKBConfig] = None
    ):
        """
        Initialize SearchResultCache.

        Args:
            embedding_service: EmbeddingService for generating query embeddings
            config: SearchKBConfig instance
        """
        self.config = config or get_config()
        self._embedding_service = embedding_service
        self._cache = SemanticCache(
            config=config,
            max_size=self.config.semantic_cache_max_size if hasattr(self.config, 'semantic_cache_max_size') else 1000,
            similarity_threshold=self.config.semantic_cache_threshold if hasattr(self.config, 'semantic_cache_threshold') else 0.95,
            default_ttl=self.config.semantic_cache_ttl if hasattr(self.config, 'semantic_cache_ttl') else 3600.0
        )
        self._enabled = self.config.semantic_cache_enabled if hasattr(self.config, 'semantic_cache_enabled') else True

    def set_embedding_service(self, embedding_service: Any):
        """Set embedding service for query embeddings."""
        self._embedding_service = embedding_service

    async def get_cached_results(
        self,
        query: str,
        collection: Optional[str] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get cached search results.

        Args:
            query: Search query
            collection: Optional collection filter

        Returns:
            Cached results or None
        """
        if not self._enabled:
            return None

        cache_key = f"{collection}:{query}" if collection else query

        # Get query embedding for semantic matching
        query_embedding = None
        if self._embedding_service:
            try:
                query_embedding = await self._embedding_service.async_get_dense_embedding(query)
            except Exception as e:
                logger.debug("cache_embedding_failed", error=str(e))

        return await self._cache.get(cache_key, query_embedding)

    async def cache_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        collection: Optional[str] = None,
        ttl: Optional[float] = None
    ):
        """
        Cache search results.

        Args:
            query: Search query
            results: Results to cache
            collection: Optional collection filter
            ttl: Time to live in seconds
        """
        if not self._enabled:
            return

        cache_key = f"{collection}:{query}" if collection else query

        # Get query embedding for semantic matching
        query_embedding = None
        if self._embedding_service:
            try:
                query_embedding = await self._embedding_service.async_get_dense_embedding(query)
            except Exception as e:
                logger.debug("cache_embedding_failed", error=str(e))

        await self._cache.set(
            cache_key,
            results,
            query_embedding=query_embedding,
            ttl=ttl,
            metadata={"collection": collection}
        )

    async def invalidate(self, query: str, collection: Optional[str] = None):
        """Invalidate cache for query."""
        cache_key = f"{collection}:{query}" if collection else query
        await self._cache.invalidate(cache_key)

    async def clear(self):
        """Clear all cached results."""
        await self._cache.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        stats = self._cache.get_stats()
        stats["enabled"] = self._enabled
        return stats

    async def start_cleanup_loop(self, interval: Optional[float] = None):
        """Start background cleanup loop on underlying cache."""
        await self._cache.start_cleanup_loop(interval)

    async def close(self):
        """Close the cache and stop cleanup loop."""
        await self._cache.close()
        logger.info("search_result_cache_closed")


# Global cache instance
_search_cache: Optional[SearchResultCache] = None


def get_search_cache(
    embedding_service: Optional[Any] = None
) -> SearchResultCache:
    """Get or create global SearchResultCache instance."""
    global _search_cache
    if _search_cache is None:
        _search_cache = SearchResultCache(embedding_service=embedding_service)
    elif embedding_service is not None:
        _search_cache.set_embedding_service(embedding_service)
    return _search_cache


async def reset_search_cache() -> None:
    """Reset the global search cache for test isolation."""
    global _search_cache
    if _search_cache is not None:
        await _search_cache.close()
        _search_cache = None
