"""
Reranker Module for Search KB
Provides cross-encoder based reranking to improve search precision.
"""
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple, Any
import structlog

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False

from .config import SearchKBConfig, get_config

logger = structlog.get_logger(__name__)


class RerankerResult:
    """Represents a reranked result with original and reranked scores."""

    def __init__(
        self,
        content: str,
        original_score: float,
        rerank_score: float,
        metadata: dict = None
    ):
        self.content = content
        self.original_score = original_score
        self.rerank_score = rerank_score
        self.metadata = metadata or {}

    @property
    def combined_score(self) -> float:
        """
        Calculate combined score using weighted average.
        Rerank score is weighted higher as it's more precise.
        """
        return 0.3 * self.original_score + 0.7 * self.rerank_score


class CrossEncoderReranker:
    """
    Cross-encoder based reranker for improving search precision.

    Uses sentence-transformers CrossEncoder to re-score query-document pairs.
    This provides more accurate relevance scores than bi-encoder similarity.

    Supported models:
    - cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, English)
    - cross-encoder/ms-marco-MiniLM-L-12-v2 (balanced)
    - BAAI/bge-reranker-base (multilingual including Vietnamese)
    - BAAI/bge-reranker-large (better accuracy, slower)
    """

    # Vietnamese-friendly models (in order of recommendation)
    VIETNAMESE_MODELS = [
        "BAAI/bge-reranker-base",  # Good multilingual support
        "BAAI/bge-reranker-v2-m3",  # Newer version
        "cross-encoder/ms-marco-MiniLM-L-6-v2",  # Fallback
    ]

    def __init__(self, config: Optional[SearchKBConfig] = None):
        """
        Initialize CrossEncoderReranker.

        Args:
            config: SearchKBConfig instance
        """
        self.config = config or get_config()
        self._model: Optional[Any] = None
        self._initialized = False
        self._executor = ThreadPoolExecutor(max_workers=2)

    def initialize(self) -> bool:
        """
        Initialize the cross-encoder model.

        Returns:
            True if initialization successful, False otherwise
        """
        if self._initialized:
            return self._model is not None

        if not CROSS_ENCODER_AVAILABLE:
            logger.warning(
                "cross_encoder_not_available",
                message="sentence-transformers not installed. Install with: pip install sentence-transformers"
            )
            self._initialized = True
            return False

        if not self.config.reranker_enabled:
            logger.info("reranker_disabled")
            self._initialized = True
            return False

        try:
            model_name = self.config.reranker_model_name

            # Check for local model path
            if self.config.reranker_model_path and os.path.exists(self.config.reranker_model_path):
                logger.info("loading_local_reranker", path=self.config.reranker_model_path)
                model_name = self.config.reranker_model_path

            device = "cuda" if self.config.use_gpu else "cpu"

            self._model = CrossEncoder(
                model_name,
                max_length=self.config.reranker_max_length,
                device=device
            )

            logger.info(
                "reranker_initialized",
                model=model_name,
                device=device,
                max_length=self.config.reranker_max_length
            )
            self._initialized = True
            return True

        except Exception as e:
            logger.error("reranker_init_failed", error=str(e))
            self._initialized = True
            return False

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """
        Rerank documents by relevance to query.

        Args:
            query: Search query
            documents: List of document texts to rerank
            top_k: Number of top results to return (None = all)

        Returns:
            List of (original_index, rerank_score) tuples, sorted by score descending
        """
        if not self._initialized:
            self.initialize()

        if self._model is None or not documents:
            # Return original order with default scores
            return [(i, 1.0) for i in range(min(top_k or len(documents), len(documents)))]

        try:
            # Create query-document pairs
            pairs = [[query, doc] for doc in documents]

            # Get reranker scores
            scores = self._model.predict(
                pairs,
                batch_size=self.config.reranker_batch_size,
                show_progress_bar=False
            )

            # Create indexed scores
            indexed_scores = [(i, float(score)) for i, score in enumerate(scores)]

            # Sort by score descending
            indexed_scores.sort(key=lambda x: x[1], reverse=True)

            # Apply top_k
            if top_k is not None:
                indexed_scores = indexed_scores[:top_k]

            logger.debug(
                "rerank_complete",
                query_preview=query[:50],
                num_docs=len(documents),
                top_k=top_k
            )

            return indexed_scores

        except Exception as e:
            logger.error("rerank_failed", error=str(e))
            # Fallback to original order
            return [(i, 1.0) for i in range(min(top_k or len(documents), len(documents)))]

    def rerank_with_scores(
        self,
        query: str,
        documents: List[Tuple[str, float, dict]],
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None
    ) -> List[RerankerResult]:
        """
        Rerank documents while preserving original scores and metadata.

        Args:
            query: Search query
            documents: List of (content, original_score, metadata) tuples
            top_k: Number of top results to return
            score_threshold: Minimum rerank score threshold

        Returns:
            List of RerankerResult objects sorted by combined score
        """
        if not documents:
            return []

        if not self._initialized:
            self.initialize()

        # Extract document texts
        doc_texts = [doc[0] for doc in documents]

        # Get reranked indices and scores
        reranked = self.rerank(query, doc_texts, top_k=None)  # Rerank all first

        # Build results with both scores
        results = []
        for orig_idx, rerank_score in reranked:
            content, orig_score, metadata = documents[orig_idx]

            # Apply threshold
            if score_threshold is not None and rerank_score < score_threshold:
                continue

            results.append(RerankerResult(
                content=content,
                original_score=orig_score,
                rerank_score=rerank_score,
                metadata=metadata
            ))

        # Sort by combined score
        results.sort(key=lambda x: x.combined_score, reverse=True)

        # Apply top_k
        if top_k is not None:
            results = results[:top_k]

        return results

    def is_ready(self) -> bool:
        """Check if reranker is ready for use."""
        return self._initialized and self._model is not None

    async def async_rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        timeout: Optional[float] = None
    ) -> List[Tuple[int, float]]:
        """
        Async rerank with timeout support.

        Args:
            query: Search query
            documents: List of document texts to rerank
            top_k: Number of top results to return
            timeout: Timeout in seconds (uses config default if None)

        Returns:
            List of (original_index, rerank_score) tuples
        """
        if timeout is None:
            timeout = self.config.reranker_timeout

        try:
            loop = asyncio.get_event_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    self._executor,
                    lambda: self.rerank(query, documents, top_k)
                ),
                timeout=timeout
            )
            return result
        except asyncio.TimeoutError:
            logger.warning(
                "reranker_timeout",
                timeout=timeout,
                num_docs=len(documents),
                message="Reranker operation timed out, returning original order"
            )
            # Return original order on timeout
            return [(i, 1.0) for i in range(min(top_k or len(documents), len(documents)))]
        except Exception as e:
            logger.error("async_rerank_failed", error=str(e))
            return [(i, 1.0) for i in range(min(top_k or len(documents), len(documents)))]

    async def async_rerank_with_scores(
        self,
        query: str,
        documents: List[Tuple[str, float, dict]],
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        timeout: Optional[float] = None
    ) -> List[RerankerResult]:
        """
        Async rerank with timeout support, preserving original scores.

        Args:
            query: Search query
            documents: List of (content, original_score, metadata) tuples
            top_k: Number of top results to return
            score_threshold: Minimum rerank score threshold
            timeout: Timeout in seconds (uses config default if None)

        Returns:
            List of RerankerResult objects
        """
        if timeout is None:
            timeout = self.config.reranker_timeout

        try:
            loop = asyncio.get_event_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    self._executor,
                    lambda: self.rerank_with_scores(query, documents, top_k, score_threshold)
                ),
                timeout=timeout
            )
            return result
        except asyncio.TimeoutError:
            logger.warning(
                "reranker_timeout",
                timeout=timeout,
                num_docs=len(documents),
                message="Reranker operation timed out, returning original order"
            )
            # Return documents with default rerank scores
            results = []
            for content, orig_score, metadata in documents[:top_k] if top_k else documents:
                results.append(RerankerResult(
                    content=content,
                    original_score=orig_score,
                    rerank_score=1.0,
                    metadata=metadata
                ))
            return results
        except Exception as e:
            logger.error("async_rerank_with_scores_failed", error=str(e))
            return []


# Global reranker instance
_reranker: Optional[CrossEncoderReranker] = None


def get_reranker() -> CrossEncoderReranker:
    """Get or create global CrossEncoderReranker instance."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker


def reset_reranker() -> None:
    """Reset the global reranker for test isolation."""
    global _reranker
    if _reranker is not None:
        if _reranker._executor is not None:
            _reranker._executor.shutdown(wait=False)
        _reranker = None
