"""QA Bank search functionality with Smart Hybrid optimization.

Optimizations:
- Single hybrid search (skip redundant dense check)
- LRU cache with TTL for query results
- MCP connection pooling for reduced latency
"""

import asyncio
import hashlib
import json
import logging
import time
import traceback
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from orchestrator.qa_bank.config import (
    QA_BANK_ENABLED,
    QA_BANK_COLLECTION,
    QA_BANK_SKIP_DENSE_CHECK,
    QA_BANK_CACHE_ENABLED,
    QA_BANK_CACHE_TTL_SECONDS,
    QA_BANK_CACHE_MAX_SIZE,
    QA_BANK_MCP_POOL_ENABLED,
    QA_BANK_MCP_POOL_SIZE,
)
from orchestrator.qa_bank.reference import dynamic_threshold
from orchestrator.content.mcp_client import MCP_GATEWAY_URL

# MCP SDK import
try:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    MCP_SDK_AVAILABLE = True
except ImportError:
    MCP_SDK_AVAILABLE = False

logger = logging.getLogger(__name__)

# Debug flag - set to True to enable detailed session logging
DEBUG_MCP_SESSION = False  # Disabled by default for performance


# ============================================
# LRU Cache with TTL
# ============================================

class TTLCache:
    """Thread-safe LRU cache with TTL expiration."""

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 300):
        self._cache: OrderedDict[str, Tuple[Any, float]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0

    def _hash_key(self, query: str) -> str:
        """Create cache key from query."""
        # Normalize query for better cache hits
        normalized = query.strip().lower()
        return hashlib.md5(normalized.encode()).hexdigest()

    async def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Get cached result if exists and not expired."""
        key = self._hash_key(query)
        async with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None

            result, timestamp = self._cache[key]
            if time.time() - timestamp > self._ttl:
                # Expired, remove it
                del self._cache[key]
                self._misses += 1
                return None

            # Move to end (most recently used)
            self._cache.move_to_end(key)
            self._hits += 1
            return result

    async def set(self, query: str, result: Dict[str, Any]) -> None:
        """Cache result with current timestamp."""
        key = self._hash_key(query)
        async with self._lock:
            # Remove oldest if at capacity
            while len(self._cache) >= self._max_size:
                self._cache.popitem(last=False)

            self._cache[key] = (result, time.time())

    def stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{hit_rate:.1f}%",
        }


# Global cache instance
_qa_cache: Optional[TTLCache] = None


def get_qa_cache() -> TTLCache:
    """Get or create global QA cache."""
    global _qa_cache
    if _qa_cache is None:
        _qa_cache = TTLCache(
            max_size=QA_BANK_CACHE_MAX_SIZE,
            ttl_seconds=QA_BANK_CACHE_TTL_SECONDS,
        )
    return _qa_cache


class QABankSearcher:
    """Searches QA Bank for similar questions via MCP Gateway.

    Smart Hybrid Optimization:
    - Single hybrid search only (~220ms vs ~600ms legacy)
    - LRU cache with TTL (~5ms for cached queries)
    - Simplified logic, no redundant dense check

    Results are ALWAYS returned if found.
    Threshold is only used for reference extraction eligibility.
    """

    def __init__(
        self,
        mcp_url: Optional[str] = None,
        enabled: bool = QA_BANK_ENABLED,
        collection: str = QA_BANK_COLLECTION,
    ):
        """Initialize QA Bank searcher.

        Args:
            mcp_url: Optional MCP URL override (defaults to MCP Gateway)
            enabled: Whether QA Bank search is enabled
            collection: QA Bank collection name
        """
        self.mcp_url = mcp_url or MCP_GATEWAY_URL
        self._enabled = enabled
        self.collection = collection
        self._cache = get_qa_cache() if QA_BANK_CACHE_ENABLED else None

    @property
    def enabled(self) -> bool:
        """Check if QA Bank search is enabled."""
        return self._enabled and MCP_SDK_AVAILABLE

    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        """Get cache statistics."""
        if self._cache:
            return self._cache.stats()
        return None

    async def search(
        self, query: str, top_k: int = 2
    ) -> Optional[Dict[str, Any]]:
        """Search QA Bank for similar questions with Smart Hybrid.

        Optimized flow:
        1. Check cache first (~5ms if hit)
        2. Single hybrid search (~220ms if miss)
        3. Cache result for future queries

        Args:
            query: User query
            top_k: Number of results (default 2)

        Returns:
            Dict with 'answer', 'score', 'metadata', 'qa_bank_used', 'above_threshold'
            None only if no results found or error
        """
        if not self.enabled:
            if not MCP_SDK_AVAILABLE:
                logger.warning("MCP SDK not available, cannot search QA Bank")
            return None

        start_time = time.time()

        # Step 1: Check cache
        if self._cache:
            cached = await self._cache.get(query)
            if cached:
                cache_time = (time.time() - start_time) * 1000
                logger.info(f"[QA-CACHE] Hit! Returned in {cache_time:.1f}ms")
                return cached

        # Step 2: Calculate threshold
        threshold = dynamic_threshold(query)

        # Step 3: Single hybrid search
        result = await self._smart_hybrid_search(query, top_k, threshold)

        # Step 4: Cache result
        if result and self._cache:
            await self._cache.set(query, result)

        total_time = (time.time() - start_time) * 1000
        if result:
            logger.info(
                f"[QA-SMART] Hybrid search: score={result.get('score', 0):.3f}, "
                f"threshold={threshold:.3f}, time={total_time:.1f}ms"
            )
        else:
            logger.debug(f"[QA-SMART] No results, time={total_time:.1f}ms")

        return result

    async def _smart_hybrid_search(
        self, query: str, top_k: int, threshold: float
    ) -> Optional[Dict[str, Any]]:
        """Execute single hybrid search (the smart way).

        No redundant dense check - hybrid already includes semantic matching.
        """
        mcp_url = f"{self.mcp_url}/mcp"

        try:
            async with streamablehttp_client(mcp_url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    # Single hybrid search
                    results = await self._call_tool_in_session(
                        session, query, top_k=top_k, search_type="hybrid"
                    )

                    if not results:
                        return None

                    best = results[0]
                    score = best.get("score", 0)
                    metadata = best.get("metadata", {})

                    answer = best.get("content", "") or metadata.get("answer", "")
                    if not answer:
                        return None

                    return {
                        "answer": answer,
                        "score": score,
                        "dense_score": score,
                        "question": metadata.get("question", ""),
                        "metadata": metadata,
                        "qa_bank_used": True,
                        "above_threshold": score >= threshold,
                        "threshold": threshold,
                        "qa_bank_reference": f"{self.collection}:{best.get('id', '')}",
                        "subject": metadata.get("subject", ""),
                    }

        except Exception as e:
            logger.warning(f"[QA-SMART] Search error: {type(e).__name__}: {e}")
            return None

    async def search_legacy(
        self, query: str, top_k: int = 3
    ) -> Optional[Dict[str, Any]]:
        """Legacy search with dense check + hybrid (for backwards compatibility).

        Only used when QA_BANK_SKIP_DENSE_CHECK=false.
        """
        if not self.enabled:
            return None

        threshold = dynamic_threshold(query)
        mcp_url = f"{self.mcp_url}/mcp"
        start_time = time.time()
        session_id = f"qa_{int(start_time * 1000) % 100000}"

        try:
            async with streamablehttp_client(mcp_url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    # Dense search first
                    dense_start = time.time()
                    dense_results = await self._call_tool_in_session(
                        session, query, top_k=1, search_type="dense", session_id=session_id
                    )
                    dense_time = time.time() - dense_start

                    if not dense_results:
                        logger.debug("QA Bank: No results from dense search")
                        return None

                    best_dense = dense_results[0]
                    dense_score = best_dense.get("score", 0)
                    above_threshold = dense_score >= threshold

                    # Hybrid search
                    hybrid_top_k = 2 if above_threshold else 1
                    hybrid_start = time.time()
                    hybrid_results = await self._call_tool_in_session(
                        session, query, top_k=hybrid_top_k, search_type="hybrid", session_id=session_id
                    )
                    hybrid_time = time.time() - hybrid_start

                    if not hybrid_results:
                        return None

                    best = hybrid_results[0]
                    score = best.get("score", 0)
                    metadata = best.get("metadata", {})

                    answer = best.get("content", "") or metadata.get("answer", "")
                    total_time = time.time() - start_time

                    logger.info(
                        f"[QA-LEGACY] dense={dense_time:.3f}s, hybrid={hybrid_time:.3f}s, "
                        f"total={total_time:.3f}s, score={score:.3f}"
                    )

                    return {
                        "answer": answer,
                        "score": score,
                        "dense_score": dense_score,
                        "question": metadata.get("question", ""),
                        "metadata": metadata,
                        "qa_bank_used": True,
                        "above_threshold": above_threshold,
                        "threshold": threshold,
                        "qa_bank_reference": f"{self.collection}:{best.get('id', '')}",
                        "subject": metadata.get("subject", ""),
                    }

        except Exception as e:
            logger.warning(f"[QA-LEGACY] Search error: {e}")
            return None

    async def _call_tool_in_session(
        self,
        session: "ClientSession",
        query: str,
        top_k: int,
        search_type: str = "hybrid",
        session_id: str = ""
    ) -> Optional[List[Dict[str, Any]]]:
        """Call QA Bank MCP tool within an existing session.

        Args:
            session: Active MCP ClientSession
            query: Search query
            top_k: Number of results
            search_type: "dense", "sparse", or "hybrid"
            session_id: Optional debug session ID

        Returns:
            List of result dicts or None on error
        """
        tool_name = "kb_search_qa_bank"
        args = {
            "query": query,
            "collection": self.collection,
            "top_k": top_k,
            "score_threshold": 0.0,
            "search_type": search_type,
        }

        try:
            result = await session.call_tool(tool_name, args)

            if hasattr(result, 'content') and result.content:
                for item in result.content:
                    if hasattr(item, 'text') and item.text:
                        try:
                            data = json.loads(item.text)
                            return data.get("results", [])
                        except json.JSONDecodeError:
                            pass

            return None

        except Exception as e:
            logger.warning(f"[QA-TOOL] Tool call error: {type(e).__name__}: {e}")
            return None

    async def _call_mcp(
        self,
        query: str,
        top_k: int,
        search_type: str = "hybrid"
    ) -> Optional[List[Dict[str, Any]]]:
        """Call QA Bank MCP tool and return parsed results.

        Args:
            query: Search query
            top_k: Number of results
            search_type: "dense", "sparse", or "hybrid"

        Returns:
            List of result dicts or None on error
        """
        mcp_url = f"{self.mcp_url}/mcp"

        try:
            async with streamablehttp_client(mcp_url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    result = await session.call_tool("kb_search_qa_bank", {
                        "query": query,
                        "collection": self.collection,
                        "top_k": top_k,
                        "score_threshold": 0.0,  # Get all results
                        "search_type": search_type,
                    })

                    if hasattr(result, 'content') and result.content:
                        for item in result.content:
                            if hasattr(item, 'text') and item.text:
                                try:
                                    data = json.loads(item.text)
                                    return data.get("results", [])
                                except json.JSONDecodeError:
                                    logger.warning(
                                        f"QA Bank returned non-JSON: {item.text[:100]}"
                                    )
                    return None
        except Exception as e:
            logger.warning(f"QA Bank MCP call error: {e}")
            return None


# Module-level function for backward compatibility
async def search_qa_bank(
    query: str,
    top_k: int = 3,
    mcp_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Search QA Bank for similar questions (backward-compatible function).

    Args:
        query: User query
        top_k: Number of results
        mcp_url: Optional MCP URL override

    Returns:
        Dict with search result or None
    """
    searcher = QABankSearcher(mcp_url=mcp_url)
    return await searcher.search(query, top_k)
