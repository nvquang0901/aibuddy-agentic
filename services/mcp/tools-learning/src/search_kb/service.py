"""
Search KB Service
Main service class for knowledge base search operations
"""
import asyncio
import re
import threading
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING, Callable, TypeVar
import structlog

# Type variable for generic circuit breaker return type
T = TypeVar("T")

try:
    from qdrant_client import QdrantClient, AsyncQdrantClient
    from qdrant_client.models import (
        PointStruct,
        Filter,
        FieldCondition,
        MatchValue,
        SearchRequest,
        NamedVector,
        NamedSparseVector,
        SparseVector as QdrantSparseVector,
        Prefetch,
        Query,
        FusionQuery,
        Fusion
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    # Define stub types for type checking when qdrant is not installed
    if TYPE_CHECKING:
        from qdrant_client import QdrantClient, AsyncQdrantClient

from .config import SearchKBConfig, get_config
from .embeddings import EmbeddingService, SparseVector, get_embedding_service
from .circuit_breaker import CircuitBreaker, CircuitBreakerError, get_qdrant_circuit_breaker
from .reranker import CrossEncoderReranker, get_reranker
from .query_expansion import QueryExpander, get_query_expander
from .semantic_cache import SearchResultCache, get_search_cache

logger = structlog.get_logger(__name__)


class SearchResult:
    """Represents a single search result"""

    def __init__(
        self,
        collection: str,
        content: str,
        metadata: Dict[str, Any],
        score: float,
        id: Optional[str] = None
    ):
        self.collection = collection
        self.content = content
        self.metadata = metadata
        self.score = score
        self.id = id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "collection": self.collection,
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score,
            "id": self.id
        }


class SearchKBService:
    """
    Knowledge Base Search Service

    Provides hybrid search combining dense and sparse vectors
    using Reciprocal Rank Fusion (RRF) for optimal results.
    """

    def __init__(
        self,
        config: Optional[SearchKBConfig] = None,
        embedding_service: Optional[EmbeddingService] = None
    ):
        """
        Initialize SearchKBService

        Args:
            config: SearchKBConfig instance
            embedding_service: EmbeddingService instance
        """
        self.config = config or get_config()
        self.embedding_service = embedding_service or get_embedding_service()

        self._client: Optional["QdrantClient"] = None
        self._async_client: Optional["AsyncQdrantClient"] = None
        self._initialized: bool = False
        self._init_lock: threading.Lock = threading.Lock()  # Thread-safe initialization lock

        # Initialize circuit breaker if enabled
        self._circuit_breaker: Optional[CircuitBreaker] = None
        if self.config.circuit_breaker_enabled:
            self._circuit_breaker = get_qdrant_circuit_breaker(
                failure_threshold=self.config.circuit_breaker_failure_threshold,
                recovery_timeout=self.config.circuit_breaker_recovery_timeout,
                half_open_max_calls=self.config.circuit_breaker_half_open_max_calls
            )

        # Initialize reranker if enabled
        self._reranker: Optional[CrossEncoderReranker] = None
        if self.config.reranker_enabled:
            self._reranker = get_reranker()

        # Initialize query expander if enabled
        self._query_expander: Optional[QueryExpander] = None
        if self.config.query_expansion_enabled:
            self._query_expander = get_query_expander()

        # Initialize semantic cache if enabled
        self._search_cache: Optional[SearchResultCache] = None
        if self.config.semantic_cache_enabled:
            self._search_cache = get_search_cache(self.embedding_service)

    def _initialize_client(self) -> None:
        """Initialize Qdrant client"""
        if not QDRANT_AVAILABLE:
            logger.error("qdrant_not_available", message="qdrant-client not installed")
            return

        try:
            # Only use API key with HTTPS connections to avoid security warning
            qdrant_url = self.config.qdrant_url
            api_key = self.config.qdrant_api_key
            if api_key and not qdrant_url.startswith("https://"):
                logger.info(
                    "qdrant_no_api_key_for_http",
                    message="Skipping API key for non-HTTPS connection (internal network)"
                )
                api_key = None

            self._client = QdrantClient(
                url=qdrant_url,
                api_key=api_key,
                prefer_grpc=self.config.prefer_grpc,
                timeout=self.config.search_timeout
            )

            self._async_client = AsyncQdrantClient(
                url=qdrant_url,
                api_key=api_key,
                prefer_grpc=self.config.prefer_grpc,
                timeout=self.config.search_timeout
            )

            logger.info("qdrant_client_initialized", url=qdrant_url)
        except Exception as e:
            logger.error("qdrant_client_init_failed", error=str(e))

    def initialize(self) -> None:
        """Initialize service and dependencies.

        Thread-safe: Uses double-checked locking pattern to ensure
        initialization happens exactly once even with concurrent calls.
        """
        # Fast path: already initialized
        if self._initialized:
            return

        # Acquire lock for thread-safe initialization
        with self._init_lock:
            # Double-check after acquiring lock (another thread may have initialized)
            if self._initialized:
                return

            logger.info("initializing_search_kb_service")
            self._initialize_client()
            self.embedding_service.initialize()

            # Initialize reranker
            if self._reranker:
                self._reranker.initialize()

            self._initialized = True

    async def _execute_with_circuit_breaker(
        self,
        func: Callable[..., T],
        *args: Any,
        **kwargs: Any
    ) -> Optional[T]:
        """
        Execute a function with circuit breaker protection.

        Args:
            func: Async function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Function result or None if circuit is open
        """
        if self._circuit_breaker is None:
            # Circuit breaker disabled, execute directly
            return await func(*args, **kwargs)

        try:
            return await self._circuit_breaker.call(func, *args, **kwargs)
        except CircuitBreakerError as e:
            logger.warning(
                "circuit_breaker_rejected",
                state=e.state.value,
                message=str(e)
            )
            return None

    def get_circuit_breaker_stats(self) -> Optional[dict]:
        """Get circuit breaker statistics."""
        if self._circuit_breaker:
            return self._circuit_breaker.get_stats()
        return None

    def get_cache_stats(self) -> Optional[dict]:
        """Get semantic cache statistics."""
        if self._search_cache:
            return self._search_cache.get_stats()
        return None

    async def clear_cache(self):
        """Clear semantic search cache."""
        if self._search_cache:
            await self._search_cache.clear()
            logger.info("search_cache_cleared")

    async def embed(self, text: str) -> Tuple[Optional[List[float]], SparseVector]:
        """
        Generate embeddings for text

        Args:
            text: Text to embed

        Returns:
            Tuple of (dense_vector or None, sparse_vector)
        """
        if not self._initialized:
            self.initialize()

        return await self.embedding_service.async_get_embeddings(text)

    def _get_matching_collections(
        self,
        subject: str,
        kb_id: int
    ) -> List[str]:
        """
        Get collections matching subject and kb_id pattern

        Args:
            subject: Subject code (e.g., "ttnt", "vhnt")
            kb_id: Knowledge base ID

        Returns:
            List of matching collection names
        """
        if self._client is None:
            return []

        try:
            # Pattern: {subject}_{kb_id}_*
            pattern = f"{subject.lower()}_{kb_id}_"

            collections = self._client.get_collections()
            matching = [
                c.name for c in collections.collections
                if c.name.startswith(pattern)
            ]

            logger.debug(
                "matching_collections",
                pattern=pattern,
                count=len(matching)
            )
            return matching
        except Exception as e:
            logger.error("get_collections_failed", error=str(e))
            return []

    async def _async_get_matching_collections(
        self,
        subject: str,
        kb_id: int
    ) -> List[str]:
        """Async version of _get_matching_collections"""
        if self._async_client is None:
            return []

        try:
            pattern = f"{subject.lower()}_{kb_id}_"

            collections = await self._async_client.get_collections()
            matching = [
                c.name for c in collections.collections
                if c.name.startswith(pattern)
            ]

            return matching
        except Exception as e:
            logger.error("async_get_collections_failed", error=str(e))
            return []

    async def search(
        self,
        query: str,
        subject: str,
        kb_id: int,
        top_k: Optional[int] = None,
        use_cache: bool = True
    ) -> List[SearchResult]:
        """
        Hybrid search across knowledge base collections

        Args:
            query: Search query
            subject: Subject code
            kb_id: Knowledge base ID
            top_k: Number of results to return
            use_cache: Whether to use semantic cache

        Returns:
            List of SearchResult objects
        """
        # DEBUG: Log search start
        logger.debug(
            "[DEBUG] ========== KB SEARCH START ==========",
            query_preview=query[:100] if query else "",
            query_length=len(query) if query else 0,
            subject=subject,
            kb_id=kb_id,
            top_k=top_k,
            use_cache=use_cache,
        )

        if not self._initialized:
            self.initialize()

        top_k = top_k or self.config.default_top_k
        cache_key = f"{subject}:{kb_id}:{query}"

        # Check semantic cache first
        if use_cache and self._search_cache:
            cached = await self._search_cache.get_cached_results(query, cache_key)
            if cached:
                logger.debug("search_cache_hit", query=query[:50])
                return [SearchResult(**r) for r in cached]

        # Expand query if enabled
        search_query = query
        if self._query_expander:
            search_query = self._query_expander.expand_for_search(query, strategy="boost")
            if search_query != query:
                logger.debug(
                    "query_expanded",
                    original=query[:50],
                    expanded=search_query[:80]
                )

        # Get embeddings (use expanded query for better recall)
        dense_vector, sparse_vector = await self.embed(search_query)

        # Check if embedding failed - cannot proceed without dense vector
        if dense_vector is None:
            logger.error(
                "search_skipped_embedding_failed",
                query=query[:50],
                subject=subject
            )
            return []

        # Find matching collections
        collections = await self._async_get_matching_collections(subject, kb_id)

        if not collections:
            logger.warning(
                "no_matching_collections",
                subject=subject,
                kb_id=kb_id
            )
            return []

        # Search all collections in parallel using asyncio.gather
        async def search_single_collection(collection_name: str) -> List[SearchResult]:
            """Search a single collection, returning empty list on error."""
            try:
                return await self._search_collection_hybrid(
                    collection=collection_name,
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=top_k
                )
            except Exception as e:
                logger.error(
                    "collection_search_failed",
                    collection=collection_name,
                    error=str(e)
                )
                return []

        # Execute all searches in parallel
        search_tasks = [search_single_collection(c) for c in collections]
        results_per_collection = await asyncio.gather(*search_tasks)

        # Flatten results from all collections
        all_results: List[SearchResult] = []
        for results in results_per_collection:
            all_results.extend(results)

        logger.info(
            "parallel_search_complete",
            collections_searched=len(collections),
            total_results=len(all_results)
        )

        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)

        # Apply reranking if enabled and we have results
        if self._reranker and self._reranker.is_ready() and all_results:
            all_results = await self._rerank_results(query, all_results, top_k)
        else:
            all_results = all_results[:top_k]

        # Cache results for future queries
        if use_cache and self._search_cache and all_results:
            await self._search_cache.cache_results(
                query=query,
                results=[r.to_dict() for r in all_results],
                collection=cache_key,
                ttl=self.config.semantic_cache_ttl
            )

        # DEBUG: Log search end
        logger.debug(
            "[DEBUG] ========== KB SEARCH END ==========",
            results_count=len(all_results),
            top_score=all_results[0].score if all_results else 0,
            top_content_preview=all_results[0].content[:200] if all_results else "",
        )

        return all_results

    async def _rerank_results(
        self,
        query: str,
        results: List[SearchResult],
        top_k: int
    ) -> List[SearchResult]:
        """
        Rerank search results using cross-encoder.

        Args:
            query: Original search query
            results: List of SearchResult objects to rerank
            top_k: Number of top results to return

        Returns:
            Reranked list of SearchResult objects
        """
        if not results or not self._reranker:
            return results[:top_k]

        try:
            # Prepare documents for reranking (take more than top_k for reranking pool)
            pool_multiplier = self.config.reranker_pool_multiplier
            rerank_pool_size = min(len(results), top_k * pool_multiplier)
            candidates = results[:rerank_pool_size]

            # Extract content for reranking
            doc_texts = [r.content for r in candidates]

            # Get reranked indices and scores
            reranked = self._reranker.rerank(
                query=query,
                documents=doc_texts,
                top_k=top_k
            )

            # Build reranked results with configurable weights
            original_weight = self.config.reranker_original_weight
            rerank_weight = self.config.reranker_rerank_weight

            reranked_results = []
            for orig_idx, rerank_score in reranked:
                result = candidates[orig_idx]
                # Update score to combined score using configurable weights
                result.score = original_weight * result.score + rerank_weight * rerank_score
                reranked_results.append(result)

            logger.debug(
                "reranking_complete",
                original_count=len(candidates),
                reranked_count=len(reranked_results)
            )

            return reranked_results

        except ValueError as e:
            # Invalid input data (empty documents, malformed query)
            logger.warning(
                "reranking_invalid_input",
                error=str(e),
                query_len=len(query),
                num_results=len(results)
            )
            return results[:top_k]

        except (RuntimeError, MemoryError) as e:
            # Model execution errors (CUDA OOM, device errors)
            logger.error(
                "reranking_runtime_error",
                error=str(e),
                error_type=type(e).__name__,
                num_candidates=len(results[:top_k * self.config.reranker_pool_multiplier])
            )
            return results[:top_k]

        except IndexError as e:
            # Index mismatch between reranked results and candidates
            logger.error(
                "reranking_index_error",
                error=str(e),
                num_results=len(results)
            )
            return results[:top_k]

        except Exception as e:
            # Unexpected errors - log with full context for debugging
            logger.error(
                "reranking_unexpected_error",
                error=str(e),
                error_type=type(e).__name__,
                query_preview=query[:50] if query else "",
                num_results=len(results)
            )
            # Fallback to original results
            return results[:top_k]

    async def _search_collection_hybrid(
        self,
        collection: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        limit: int
    ) -> List[SearchResult]:
        """
        Execute hybrid search on a single collection using RRF

        Args:
            collection: Collection name
            dense_vector: Dense embedding
            sparse_vector: Sparse embedding
            limit: Number of results

        Returns:
            List of SearchResult objects
        """
        if self._async_client is None:
            return []

        try:
            # Build prefetch queries for RRF
            prefetch = [
                Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=self.config.dense_limit
                ),
                Prefetch(
                    query=QdrantSparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values
                    ),
                    using="sparse",
                    limit=self.config.sparse_limit
                )
            ]

            # Execute hybrid query with RRF fusion (with circuit breaker protection)
            async def _query():
                return await self._async_client.query_points(
                    collection_name=collection,
                    prefetch=prefetch,
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=limit,
                    with_payload=True
                )

            results = await self._execute_with_circuit_breaker(_query)

            # Handle circuit breaker rejection
            if results is None:
                logger.warning(
                    "search_skipped_circuit_open",
                    collection=collection
                )
                return []

            search_results = []
            for point in results.points:
                payload = point.payload or {}
                # Handle both formats: "content" (new) and "page_content" (aibuddy-ai legacy)
                content = payload.get("content") or payload.get("page_content", "")
                # Handle nested metadata (aibuddy-ai format) or flat payload
                metadata = payload.get("metadata", {})
                if not metadata:
                    # Flat payload - extract metadata fields
                    metadata = {
                        k: v for k, v in payload.items()
                        if k not in ["content", "page_content", "dense_vector", "sparse_vector"]
                    }
                search_results.append(SearchResult(
                    collection=collection,
                    content=content,
                    metadata=metadata,
                    score=point.score,
                    id=str(point.id)
                ))

            return search_results
        except Exception as e:
            logger.error(
                "hybrid_search_failed",
                collection=collection,
                error=str(e)
            )
            return []

    async def search_summary(
        self,
        class_num: int,
        lesson_num: Optional[int] = None,
        subject: Optional[str] = None
    ) -> List[SearchResult]:
        """
        Search summary collection

        Args:
            class_num: Class number (1-12)
            lesson_num: Optional lesson number
            subject: Optional subject filter

        Returns:
            List of summary SearchResult objects
        """
        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return []

        try:
            # Build filter conditions
            filter_conditions = [
                FieldCondition(
                    key="class_num",
                    match=MatchValue(value=class_num)
                )
            ]

            if lesson_num is not None:
                filter_conditions.append(
                    FieldCondition(
                        key="lesson_num",
                        match=MatchValue(value=lesson_num)
                    )
                )

            if subject is not None:
                filter_conditions.append(
                    FieldCondition(
                        key="subject",
                        match=MatchValue(value=subject.lower())
                    )
                )

            query_filter = Filter(must=filter_conditions)

            # Scroll through collection with filter
            results, _ = await self._async_client.scroll(
                collection_name=self.config.summary_collection,
                scroll_filter=query_filter,
                limit=self.config.max_summaries,
                with_payload=True
            )

            search_results = []
            for point in results:
                payload = point.payload or {}
                search_results.append(SearchResult(
                    collection=self.config.summary_collection,
                    content=payload.get("content", ""),
                    metadata={
                        k: v for k, v in payload.items()
                        if k != "content"
                    },
                    score=1.0,  # Filter match
                    id=str(point.id)
                ))

            return search_results
        except Exception as e:
            logger.error("summary_search_failed", error=str(e))
            return []

    def _calculate_qa_threshold(self, query: str) -> float:
        """
        Calculate dynamic threshold for QA Bank search based on query length.
        (Matching aibuddy-ai logic)

        Short queries (<=20 words): Higher threshold (more strict)
        Long queries (>20 words): Lower threshold (more permissive)

        Args:
            query: Search query

        Returns:
            Calculated threshold value
        """
        word_count = len(query.split())
        threshold = self.config.qa_base_threshold

        if word_count <= self.config.qa_short_query_words:
            # Short query - increase threshold (more strict matching)
            threshold = threshold + self.config.qa_adjustment_step
        else:
            # Long query - decrease threshold (more permissive)
            threshold = threshold - self.config.qa_adjustment_step

        # Clamp to min/max bounds
        threshold = max(self.config.qa_min_threshold, min(self.config.qa_max_threshold, threshold))

        logger.debug(
            "qa_threshold_calculated",
            word_count=word_count,
            threshold=threshold,
            base=self.config.qa_base_threshold
        )

        return threshold

    async def search_qa_bank(
        self,
        query: str,
        collection: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        search_type: str = "hybrid"
    ) -> List[SearchResult]:
        """
        Search QA bank collection with dynamic threshold based on query length.

        Args:
            query: Search query
            collection: QA collection name
            top_k: Number of results
            score_threshold: Optional override for score threshold.
                            If None, uses dynamic threshold based on query length.
            search_type: Type of search - "dense", "sparse", or "hybrid" (default: "hybrid")

        Returns:
            List of QA SearchResult objects filtered by threshold
        """
        # DEBUG: Log QA Bank search start
        logger.debug(
            "[DEBUG] ========== QA BANK SEARCH START ==========",
            query_preview=query[:100] if query else "",
            query_length=len(query) if query else 0,
            collection=collection,
            top_k=top_k,
            score_threshold=score_threshold,
            search_type=search_type,
        )

        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return []

        top_k = top_k or self.config.default_top_k

        # Calculate dynamic threshold if not provided
        effective_threshold = score_threshold if score_threshold is not None else self._calculate_qa_threshold(query)
        logger.debug(
            "[DEBUG] QA Bank threshold calculated",
            effective_threshold=effective_threshold,
            was_provided=score_threshold is not None,
        )

        try:
            # Check if collection exists
            collections = await self._async_client.get_collections()
            if collection not in [c.name for c in collections.collections]:
                logger.warning("qa_collection_not_found", collection=collection)
                return []

            # Get embeddings
            dense_vector, sparse_vector = await self.embed(query)

            # Check if embedding failed
            if dense_vector is None:
                logger.error(
                    "qa_search_skipped_embedding_failed",
                    query=query[:50],
                    collection=collection
                )
                return []

            # Execute query based on search_type
            if search_type == "dense":
                # Dense-only search (fast screening)
                results = await self._async_client.query_points(
                    collection_name=collection,
                    query=dense_vector,
                    using="dense",
                    limit=top_k,
                    with_payload=True
                )
            elif search_type == "sparse":
                # Sparse-only search
                results = await self._async_client.query_points(
                    collection_name=collection,
                    query=QdrantSparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values
                    ),
                    using="sparse",
                    limit=top_k,
                    with_payload=True
                )
            else:
                # Hybrid search (default)
                prefetch = [
                    Prefetch(
                        query=dense_vector,
                        using="dense",
                        limit=self.config.qa_dense_limit
                    ),
                    Prefetch(
                        query=QdrantSparseVector(
                            indices=sparse_vector.indices,
                            values=sparse_vector.values
                        ),
                        using="sparse",
                        limit=self.config.qa_sparse_limit
                    )
                ]
                results = await self._async_client.query_points(
                    collection_name=collection,
                    prefetch=prefetch,
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=top_k,
                    with_payload=True
                )

            search_results = []
            for point in results.points:
                payload = point.payload or {}
                # Handle both formats: "content" (new) and "page_content" (aibuddy-ai legacy)
                content = payload.get("content") or payload.get("page_content", "")
                # Handle nested metadata (aibuddy-ai format) or flat payload
                nested_metadata = payload.get("metadata", {})
                if nested_metadata:
                    # aibuddy-ai format with nested metadata
                    metadata = {
                        "question": payload.get("question", ""),
                        "answer": payload.get("answer", ""),
                        "types": nested_metadata.get("types", ""),
                        "kb_id": nested_metadata.get("kb_id", ""),
                        "subject": nested_metadata.get("subject", ""),
                        "lesson": nested_metadata.get("lesson", ""),
                        "description": nested_metadata.get("description", ""),
                        "file_name": nested_metadata.get("file_name", ""),
                    }
                else:
                    # Flat payload format
                    metadata = {
                        "question": payload.get("question", ""),
                        "answer": payload.get("answer", ""),
                        "types": payload.get("types", ""),
                        "kb_id": payload.get("kb_id", ""),
                        "subject": payload.get("subject", ""),
                        "lesson": payload.get("lesson", ""),
                        "description": payload.get("description", ""),
                        "file_name": payload.get("file_name", ""),
                    }
                search_results.append(SearchResult(
                    collection=collection,
                    content=content,
                    metadata=metadata,
                    score=point.score,
                    id=str(point.id)
                ))

            # Filter results by dynamic threshold
            filtered_results = [r for r in search_results if r.score >= effective_threshold]

            # DEBUG: Log QA Bank search end with details
            logger.debug(
                "[DEBUG] ========== QA BANK SEARCH END ==========",
                total_results=len(search_results),
                filtered_results=len(filtered_results),
                threshold=effective_threshold,
                top_score=search_results[0].score if search_results else 0,
                top_question=search_results[0].metadata.get("question", "")[:100] if search_results else "",
                top_answer_preview=search_results[0].metadata.get("answer", "")[:200] if search_results else "",
            )

            logger.info(
                "qa_search_complete",
                collection=collection,
                query_preview=query[:50],
                total_results=len(search_results),
                filtered_results=len(filtered_results),
                threshold=effective_threshold
            )

            return filtered_results
        except Exception as e:
            logger.error("qa_search_failed", collection=collection, error=str(e))
            return []

    async def search_tools(
        self,
        query: str,
        collection: str = "mcp_tools",
        top_k: int = 5,
        score_threshold: float = 0.5
    ) -> List[SearchResult]:
        """
        Search MCP tools collection using hybrid search.

        This method is used by tutor agent to find relevant tools.

        Args:
            query: Search query
            collection: Tools collection name (default: mcp_tools)
            top_k: Number of results
            score_threshold: Minimum score threshold

        Returns:
            List of SearchResult objects for matching tools
        """
        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return []

        try:
            # Check if collection exists
            collections = await self._async_client.get_collections()
            if collection not in [c.name for c in collections.collections]:
                logger.warning("tools_collection_not_found", collection=collection)
                return []

            # Get embeddings
            dense_vector, sparse_vector = await self.embed(query)

            # Check if embedding failed
            if dense_vector is None:
                logger.error(
                    "tools_search_skipped_embedding_failed",
                    query=query[:50],
                    collection=collection
                )
                return []

            # Execute hybrid search
            results = await self._search_collection_hybrid(
                collection=collection,
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                limit=top_k
            )

            # Filter by score threshold
            filtered_results = [r for r in results if r.score >= score_threshold]

            # Deduplicate by tool_name
            seen_tools = set()
            unique_results = []
            for r in filtered_results:
                tool_name = r.metadata.get("tool_name", "")
                if tool_name and tool_name not in seen_tools:
                    seen_tools.add(tool_name)
                    unique_results.append(r)

            return unique_results

        except Exception as e:
            logger.error("tools_search_failed", collection=collection, error=str(e))
            return []

    async def list_collections(
        self,
        prefix: Optional[str] = None
    ) -> List[str]:
        """
        List all collections, optionally filtered by prefix

        Args:
            prefix: Optional prefix filter

        Returns:
            Sorted list of collection names
        """
        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return []

        try:
            collections = await self._async_client.get_collections()
            names = [c.name for c in collections.collections]

            if prefix:
                names = [n for n in names if n.startswith(prefix)]

            return sorted(names)
        except Exception as e:
            logger.error("list_collections_failed", error=str(e))
            return []

    def is_ready(self) -> bool:
        """Check if service is ready"""
        return (
            self._initialized and
            self._client is not None and
            self.embedding_service.is_ready()
        )

    async def index_tools(
        self,
        tools: List[Dict[str, Any]],
        collection: str = "mcp_tools"
    ) -> Dict[str, Any]:
        """
        Index MCP tools into vector database.

        This method is called by tutor agent to index built-in tools at startup.

        Args:
            tools: List of tool documents with fields:
                - tool_name: Tool identifier
                - description: Tool description
                - input_schema: JSON schema (optional)
                - examples: Usage examples (optional)
                - categories: Tool categories (optional)
            collection: Target collection name

        Returns:
            Dict with indexing stats
        """
        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return {"success": False, "error": "Qdrant client not available", "indexed": 0}

        try:
            # Check if collection exists, create if not
            collections = await self._async_client.get_collections()
            collection_names = [c.name for c in collections.collections]

            if collection not in collection_names:
                # Create collection with hybrid vectors
                from qdrant_client.models import (
                    VectorParams, SparseVectorParams,
                    Distance, SparseIndexParams
                )

                await self._async_client.create_collection(
                    collection_name=collection,
                    vectors_config={
                        "dense": VectorParams(
                            size=self.config.dense_dimension,
                            distance=Distance.COSINE
                        )
                    },
                    sparse_vectors_config={
                        "sparse": SparseVectorParams(
                            index=SparseIndexParams(on_disk=False)
                        )
                    }
                )
                logger.info("created_tools_collection", collection=collection)

            # Prepare content for batch embedding
            from qdrant_client.models import PointStruct, SparseVector as QdrantSparseVector
            import uuid

            tool_contents = []
            tool_metadata = []

            for tool in tools:
                tool_name = tool.get("tool_name", "")
                description = tool.get("description", "")
                examples = tool.get("examples", [])
                categories = tool.get("categories", [])

                # Build searchable content
                content_parts = [description]
                if examples:
                    content_parts.append("Examples: " + ", ".join(examples))
                if categories:
                    content_parts.append("Categories: " + ", ".join(categories))
                content = " ".join(content_parts)

                tool_contents.append(content)
                tool_metadata.append({
                    "tool_name": tool_name,
                    "description": description,
                    "examples": examples,
                    "categories": categories,
                    "content": content
                })

            # Batch embed all contents at once
            logger.info(
                "batch_embedding_tools",
                count=len(tool_contents)
            )
            embeddings = self.embedding_service.get_embeddings_batch(
                tool_contents,
                batch_size=32
            )

            # Create points from embeddings
            points = []
            skipped = 0

            for i, (dense_vector, sparse_vector) in enumerate(embeddings):
                meta = tool_metadata[i]
                tool_name = meta["tool_name"]

                # Skip if embedding failed
                if dense_vector is None:
                    logger.warning(
                        "tool_index_skipped_embedding_failed",
                        tool_name=tool_name
                    )
                    skipped += 1
                    continue

                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, tool_name))
                points.append(PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vector,
                        "sparse": QdrantSparseVector(
                            indices=sparse_vector.indices,
                            values=sparse_vector.values
                        )
                    },
                    payload={
                        "tool_name": tool_name,
                        "content": meta["content"],
                        "description": meta["description"],
                        "examples": meta["examples"],
                        "categories": meta["categories"],
                        "metadata": {
                            "tool_name": tool_name,
                            "type": "mcp_tool"
                        }
                    }
                ))

            # Upsert points
            if points:
                await self._async_client.upsert(
                    collection_name=collection,
                    points=points
                )

            logger.info(
                "tools_indexed",
                collection=collection,
                count=len(points)
            )

            return {
                "success": True,
                "indexed": len(points),
                "collection": collection
            }

        except Exception as e:
            logger.error("index_tools_failed", error=str(e))
            return {"success": False, "error": str(e), "indexed": 0}

    async def delete_tool(
        self,
        tool_name: str,
        collection: str = "mcp_tools"
    ) -> Dict[str, Any]:
        """
        Delete a tool from vector database by tool_name.

        Args:
            tool_name: Tool identifier to delete
            collection: Collection name

        Returns:
            Dict with deletion status
        """
        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return {"success": False, "error": "Qdrant client not available", "deleted": 0}

        try:
            # Check if collection exists
            collections = await self._async_client.get_collections()
            if collection not in [c.name for c in collections.collections]:
                return {"success": False, "error": f"Collection {collection} not found", "deleted": 0}

            # Delete by filter on tool_name
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            result = await self._async_client.delete(
                collection_name=collection,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="tool_name",
                            match=MatchValue(value=tool_name)
                        )
                    ]
                )
            )

            logger.info("tool_deleted", tool_name=tool_name, collection=collection)
            return {"success": True, "deleted": 1, "tool_name": tool_name}

        except Exception as e:
            logger.error("delete_tool_failed", tool_name=tool_name, error=str(e))
            return {"success": False, "error": str(e), "deleted": 0}

    async def clear_tools(
        self,
        collection: str = "mcp_tools"
    ) -> Dict[str, Any]:
        """
        Clear all tools from a collection.

        Args:
            collection: Collection name to clear

        Returns:
            Dict with clear status
        """
        if not self._initialized:
            self.initialize()

        if self._async_client is None:
            return {"success": False, "error": "Qdrant client not available"}

        try:
            # Check if collection exists
            collections = await self._async_client.get_collections()
            if collection not in [c.name for c in collections.collections]:
                return {"success": False, "error": f"Collection {collection} not found"}

            # Delete the entire collection and recreate it
            await self._async_client.delete_collection(collection_name=collection)

            logger.info("tools_collection_cleared", collection=collection)
            return {"success": True, "collection": collection, "message": "Collection cleared"}

        except Exception as e:
            logger.error("clear_tools_failed", collection=collection, error=str(e))
            return {"success": False, "error": str(e)}

    async def health_check(self) -> Dict[str, Any]:
        """Perform health check"""
        status = {
            "initialized": self._initialized,
            "qdrant_connected": False,
            "embedding_ready": self.embedding_service.is_ready()
        }

        if self._async_client:
            try:
                await self._async_client.get_collections()
                status["qdrant_connected"] = True
            except Exception:
                pass

        status["healthy"] = all([
            status["initialized"],
            status["qdrant_connected"],
            status["embedding_ready"]
        ])

        return status


# Global service instance
_service: Optional[SearchKBService] = None


def get_search_kb_service() -> SearchKBService:
    """Get or create global SearchKBService instance"""
    global _service
    if _service is None:
        _service = SearchKBService()
    return _service


async def reset_search_kb_service() -> None:
    """Reset the global SearchKBService for test isolation."""
    global _service
    if _service is not None:
        if _service._search_cache is not None:
            await _service._search_cache.close()
        _service = None
