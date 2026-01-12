"""
Embedding Layer for Search KB
Provides dense and sparse embedding generation with multi-level caching

Caching strategy:
1. Short-term in-memory cache (10s TTL) - avoids recomputation within same request
2. Long-term Redis cache (24h TTL) - persists across requests
"""
import hashlib
import os
import time
import warnings
from collections import OrderedDict
from typing import List, Optional, Tuple, Dict, Any
import structlog

# Suppress tokenizer warnings for Vietnamese_Embedding model
# The model works correctly despite the regex pattern warning
warnings.filterwarnings(
    "ignore",
    message=".*incorrect regex pattern.*",
    category=UserWarning
)
warnings.filterwarnings(
    "ignore",
    message=".*fix_mistral_regex.*",
    category=UserWarning
)
# Suppress fastembed file size mismatch warning (model still works)
warnings.filterwarnings(
    "ignore",
    message=".*Local file sizes do not match.*",
    category=UserWarning
)

try:
    from langchain_huggingface import HuggingFaceEmbeddings
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    HUGGINGFACE_AVAILABLE = False

try:
    from fastembed import SparseTextEmbedding, SparseEmbedding
    FASTEMBED_AVAILABLE = True
except ImportError:
    FASTEMBED_AVAILABLE = False

# Try ONNX runtime for faster model loading (3-5x faster)
try:
    import onnxruntime as ort
    from transformers import AutoTokenizer
    import numpy as np
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    from resource_optimization.cache import Cache, CacheConfig, CacheBackend
    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False

from .config import SearchKBConfig, get_config

logger = structlog.get_logger(__name__)

# Short-term in-memory cache settings
SHORT_TERM_CACHE_TTL = 10  # seconds
SHORT_TERM_CACHE_MAX_SIZE = 100  # max entries


class ShortTermCache:
    """
    Simple in-memory LRU cache with TTL for short-term embedding caching.

    Optimized for avoiding redundant embedding computations within the same
    request or closely-timed requests (e.g., dense + hybrid search).

    Thread-safe for single-threaded async context (no locks needed).
    """

    def __init__(self, max_size: int = SHORT_TERM_CACHE_MAX_SIZE, ttl: int = SHORT_TERM_CACHE_TTL):
        self._cache: OrderedDict[str, Tuple[float, Any]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache if exists and not expired."""
        if key not in self._cache:
            self._misses += 1
            return None

        timestamp, value = self._cache[key]
        if time.time() - timestamp > self._ttl:
            # Expired - remove and return None
            del self._cache[key]
            self._misses += 1
            return None

        # Move to end (LRU)
        self._cache.move_to_end(key)
        self._hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        """Set value in cache with current timestamp."""
        # Remove oldest if at capacity
        if len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)

        self._cache[key] = (time.time(), value)

    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "ttl": self._ttl,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0,
        }


class SparseVector:
    """Represents a sparse vector with indices and values"""

    def __init__(self, indices: List[int], values: List[float]):
        self.indices = indices
        self.values = values

    def to_dict(self) -> Dict[str, Any]:
        return {
            "indices": self.indices,
            "values": self.values
        }

    @classmethod
    def from_fastembed(cls, embedding: Any) -> "SparseVector":
        """Convert fastembed sparse embedding to SparseVector"""
        if hasattr(embedding, 'indices') and hasattr(embedding, 'values'):
            # Use tolist() to convert numpy arrays to Python native types
            # This avoids numpy.int64/float64 serialization issues with Pydantic
            indices = embedding.indices.tolist() if hasattr(embedding.indices, 'tolist') else list(embedding.indices)
            values = embedding.values.tolist() if hasattr(embedding.values, 'tolist') else list(embedding.values)
            return cls(indices=indices, values=values)
        return cls(indices=[], values=[])

    @classmethod
    def empty(cls) -> "SparseVector":
        """Create empty sparse vector"""
        return cls(indices=[], values=[])


class EmbeddingService:
    """
    Handles embedding generation for both dense and sparse vectors

    Uses:
    - AITeamVN/Vietnamese_Embedding for dense vectors (768 dimensions)
    - Qdrant/bm25 for sparse vectors via FastEmbed

    Features:
    - Redis caching for embeddings (TTL: 24h by default)
    - Fallback to in-memory cache if Redis unavailable
    """

    def __init__(self, config: Optional[SearchKBConfig] = None):
        """
        Initialize EmbeddingService

        Args:
            config: SearchKBConfig instance
        """
        self.config = config or get_config()
        self._dense_model: Optional[Any] = None
        self._sparse_model: Optional[Any] = None
        self._initialized = False
        self._cache: Optional[Any] = None
        self._cache_initialized = False
        # ONNX-specific fields
        self._onnx_session: Optional[Any] = None  # onnxruntime.InferenceSession
        self._onnx_tokenizer: Optional[Any] = None
        self._use_onnx = False
        # Short-term in-memory cache (10s TTL) - avoids redundant embedding within same request
        self._short_term_cache = ShortTermCache()

    async def _init_cache(self):
        """Initialize embedding cache"""
        if self._cache_initialized:
            return

        if not CACHE_AVAILABLE or not self.config.embedding_cache_enabled:
            logger.info("embedding_cache_disabled")
            self._cache_initialized = True
            return

        try:
            cache_config = CacheConfig(
                backend=CacheBackend.REDIS if self.config.redis_url else CacheBackend.MEMORY,
                default_ttl_seconds=self.config.embedding_cache_ttl,
                redis_url=self.config.redis_url,
                redis_prefix="emb:",
                max_size=50000,  # Max 50k embeddings in memory
            )
            self._cache = Cache(cache_config)
            await self._cache.initialize()
            logger.info(
                "embedding_cache_initialized",
                backend=cache_config.backend.value,
                ttl=self.config.embedding_cache_ttl
            )
        except Exception as e:
            logger.warning("embedding_cache_init_failed", error=str(e))
            self._cache = None

        self._cache_initialized = True

    def _cache_key(self, text: str, embed_type: str) -> str:
        """Generate cache key from text hash"""
        text_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
        return f"{embed_type}:{text_hash}"

    def _initialize_dense_model(self):
        """Initialize dense embedding model.

        Priority:
        1. ONNX model (3-5x faster loading) from Vietnamese_Embedding_ONNX
        2. PyTorch model from Vietnamese_Embedding
        3. Remote model from HuggingFace Hub
        """
        import time
        start_time = time.time()

        # Try ONNX model first (much faster loading)
        if ONNX_AVAILABLE:
            # Use explicit onnx_model_path if set, otherwise derive from dense_model_path
            if self.config.onnx_model_path:
                onnx_path = self.config.onnx_model_path
            else:
                onnx_path = self.config.dense_model_path.replace("Vietnamese_Embedding", "Vietnamese_Embedding_ONNX")
            onnx_model_file = os.path.join(onnx_path, "model.onnx")
            if os.path.exists(onnx_model_file):
                try:
                    logger.info("loading_onnx_dense_model", path=onnx_path)
                    # Use onnxruntime directly for Vietnamese_Embedding ONNX model
                    # Model outputs: ['token_embeddings', 'sentence_embedding']
                    self._onnx_session = ort.InferenceSession(
                        onnx_model_file,
                        providers=["CPUExecutionProvider"]
                    )
                    self._onnx_tokenizer = AutoTokenizer.from_pretrained(onnx_path)
                    self._use_onnx = True

                    load_time = time.time() - start_time
                    logger.info(
                        "onnx_dense_model_initialized",
                        path=onnx_path,
                        load_time_seconds=load_time,
                        dimension=self.config.embedding_dimension
                    )
                    return
                except Exception as e:
                    logger.warning("onnx_model_load_failed", error=str(e), fallback="pytorch")

        # Fallback to HuggingFace/PyTorch model
        if not HUGGINGFACE_AVAILABLE:
            logger.warning(
                "huggingface_not_available",
                message="langchain-huggingface not installed"
            )
            return

        try:
            # Check if local model exists
            model_path = self.config.dense_model_path
            if os.path.exists(model_path):
                logger.info("loading_local_dense_model", path=model_path)
                model_name = model_path
            else:
                logger.info("loading_remote_dense_model", name=self.config.dense_model_name)
                model_name = self.config.dense_model_name

            model_kwargs = {'device': 'cuda' if self.config.use_gpu else 'cpu'}
            encode_kwargs = {'normalize_embeddings': True}

            self._dense_model = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs,
                cache_folder=self.config.model_cache_dir
            )

            load_time = time.time() - start_time
            logger.info(
                "dense_model_initialized",
                model=model_name,
                load_time_seconds=load_time,
                dimension=self.config.embedding_dimension
            )
        except Exception as e:
            logger.error("dense_model_init_failed", error=str(e))
            self._dense_model = None

    def _initialize_sparse_model(self):
        """Initialize sparse embedding model"""
        if not FASTEMBED_AVAILABLE:
            logger.warning(
                "fastembed_not_available",
                message="fastembed not installed"
            )
            return

        try:
            self._sparse_model = SparseTextEmbedding(
                model_name=self.config.sparse_model_name,
                cache_dir=self.config.model_cache_dir
            )

            logger.info(
                "sparse_model_initialized",
                model=self.config.sparse_model_name
            )
        except Exception as e:
            logger.error("sparse_model_init_failed", error=str(e))
            self._sparse_model = None

    def initialize(self):
        """Initialize all embedding models"""
        if self._initialized:
            return

        logger.info("initializing_embedding_service")
        self._initialize_dense_model()
        self._initialize_sparse_model()
        self._initialized = True

    def get_dense_embedding(self, text: str) -> Optional[List[float]]:
        """
        Generate dense embedding for text

        Args:
            text: Text to embed

        Returns:
            List of floats representing dense vector, or None if embedding fails
        """
        if not self._initialized:
            self.initialize()

        # Use ONNX model if available (faster inference)
        if self._use_onnx and self._onnx_session is not None and self._onnx_tokenizer is not None:
            try:
                inputs = self._onnx_tokenizer(
                    text,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="np"  # Use numpy for ONNX
                )
                # Run ONNX inference - model outputs 'sentence_embedding' directly
                onnx_inputs = {
                    'input_ids': inputs['input_ids'],
                    'attention_mask': inputs['attention_mask']
                }
                outputs = self._onnx_session.run(None, onnx_inputs)
                # outputs[1] is sentence_embedding (already normalized by model)
                embedding = outputs[1].squeeze()
                return embedding.tolist()
            except Exception as e:
                logger.error("onnx_embedding_failed", error=str(e), text_preview=text[:50])
                return None

        # Fallback to HuggingFace model
        if self._dense_model is None:
            logger.warning("dense_model_not_available")
            return None

        try:
            embedding = self._dense_model.embed_query(text)
            return embedding
        except Exception as e:
            logger.error("dense_embedding_failed", error=str(e), text_preview=text[:50])
            return None

    def get_sparse_embedding(self, text: str) -> SparseVector:
        """
        Generate sparse embedding for text using BM25

        Args:
            text: Text to embed

        Returns:
            SparseVector with indices and values
        """
        if not self._initialized:
            self.initialize()

        if self._sparse_model is None:
            logger.warning("sparse_model_not_available")
            return SparseVector.empty()

        try:
            # FastEmbed returns generator, get first result
            embeddings = list(self._sparse_model.embed([text]))
            if embeddings:
                return SparseVector.from_fastembed(embeddings[0])
            return SparseVector.empty()
        except Exception as e:
            logger.error("sparse_embedding_failed", error=str(e), text_preview=text[:50])
            return SparseVector.empty()

    def get_embeddings(self, text: str) -> Tuple[Optional[List[float]], SparseVector]:
        """
        Generate both dense and sparse embeddings

        Args:
            text: Text to embed

        Returns:
            Tuple of (dense_vector or None, sparse_vector)
        """
        dense = self.get_dense_embedding(text)
        sparse = self.get_sparse_embedding(text)
        return dense, sparse

    def get_dense_embeddings_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> List[Optional[List[float]]]:
        """
        Generate dense embeddings for multiple texts in batches.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per batch (uses config default if None)

        Returns:
            List of embeddings (None for failed texts)
        """
        if batch_size is None:
            batch_size = self.config.embedding_batch_size
        if not self._initialized:
            self.initialize()

        # Use ONNX model if available
        if self._use_onnx and self._onnx_session is not None and self._onnx_tokenizer is not None:
            results: List[Optional[List[float]]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                try:
                    inputs = self._onnx_tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="np"  # Use numpy for ONNX
                    )
                    # Run ONNX inference - model outputs 'sentence_embedding' directly
                    onnx_inputs = {
                        'input_ids': inputs['input_ids'],
                        'attention_mask': inputs['attention_mask']
                    }
                    outputs = self._onnx_session.run(None, onnx_inputs)
                    # outputs[1] is sentence_embedding (already normalized by model)
                    embeddings = outputs[1]
                    for embedding in embeddings:
                        results.append(embedding.tolist())
                    logger.debug(
                        "onnx_batch_embedding_complete",
                        batch_idx=i // batch_size,
                        batch_size=len(batch)
                    )
                except Exception as e:
                    logger.error(
                        "onnx_batch_embedding_failed",
                        batch_idx=i // batch_size,
                        error=str(e)
                    )
                    results.extend([None] * len(batch))
            return results

        # Fallback to HuggingFace model
        if self._dense_model is None:
            logger.warning("dense_model_not_available_for_batch")
            return [None] * len(texts)

        results = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                # HuggingFaceEmbeddings has embed_documents for batch
                batch_embeddings = self._dense_model.embed_documents(batch)
                results.extend(batch_embeddings)
                logger.debug(
                    "batch_embedding_complete",
                    batch_idx=i // batch_size,
                    batch_size=len(batch)
                )
            except Exception as e:
                logger.error(
                    "batch_embedding_failed",
                    batch_idx=i // batch_size,
                    error=str(e)
                )
                # Mark all in batch as failed
                results.extend([None] * len(batch))

        return results

    def get_sparse_embeddings_batch(
        self,
        texts: List[str]
    ) -> List[SparseVector]:
        """
        Generate sparse embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of SparseVectors
        """
        if not self._initialized:
            self.initialize()

        if self._sparse_model is None:
            logger.warning("sparse_model_not_available_for_batch")
            return [SparseVector.empty() for _ in texts]

        try:
            # FastEmbed supports batch embedding natively
            embeddings = list(self._sparse_model.embed(texts))
            results = [SparseVector.from_fastembed(e) for e in embeddings]
            logger.debug("sparse_batch_embedding_complete", count=len(texts))
            return results
        except Exception as e:
            logger.error("sparse_batch_embedding_failed", error=str(e))
            return [SparseVector.empty() for _ in texts]

    def get_embeddings_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> List[Tuple[Optional[List[float]], SparseVector]]:
        """
        Generate both dense and sparse embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            batch_size: Batch size for dense embeddings (uses config default if None)

        Returns:
            List of (dense_vector or None, sparse_vector) tuples
        """
        if batch_size is None:
            batch_size = self.config.embedding_batch_size
        dense_embeddings = self.get_dense_embeddings_batch(texts, batch_size)
        sparse_embeddings = self.get_sparse_embeddings_batch(texts)

        return list(zip(dense_embeddings, sparse_embeddings))

    async def async_get_dense_embedding(self, text: str) -> Optional[List[float]]:
        """Async wrapper for dense embedding with multi-level caching

        Caching hierarchy:
        1. Short-term in-memory cache (10s TTL) - fastest, avoids Redis roundtrip
        2. Long-term Redis cache (24h TTL) - persistent across requests

        Returns:
            Dense embedding vector, or None if embedding fails
        """
        cache_key = self._cache_key(text, "dense")

        # Level 1: Check short-term in-memory cache first (fastest)
        cached = self._short_term_cache.get(cache_key)
        if cached is not None:
            logger.debug("dense_embedding_short_term_hit", text_preview=text[:30])
            return cached

        # Level 2: Check Redis cache
        await self._init_cache()
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                logger.debug("dense_embedding_redis_hit", text_preview=text[:30])
                # Populate short-term cache for subsequent calls
                self._short_term_cache.set(cache_key, cached)
                return cached

        # Generate embedding
        embedding = self.get_dense_embedding(text)

        # Cache result only if embedding succeeded
        if embedding is not None:
            # Always cache to short-term (fast)
            self._short_term_cache.set(cache_key, embedding)
            # Cache to Redis if available
            if self._cache:
                await self._cache.set(cache_key, embedding)
            logger.debug("dense_embedding_cached", text_preview=text[:30])

        return embedding

    async def async_get_sparse_embedding(self, text: str) -> SparseVector:
        """Async wrapper for sparse embedding with multi-level caching

        Caching hierarchy:
        1. Short-term in-memory cache (10s TTL) - fastest, avoids Redis roundtrip
        2. Long-term Redis cache (24h TTL) - persistent across requests
        """
        cache_key = self._cache_key(text, "sparse")

        # Level 1: Check short-term in-memory cache first (fastest)
        cached = self._short_term_cache.get(cache_key)
        if cached is not None:
            logger.debug("sparse_embedding_short_term_hit", text_preview=text[:30])
            return SparseVector(
                indices=cached.get("indices", []),
                values=cached.get("values", [])
            )

        # Level 2: Check Redis cache
        await self._init_cache()
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                logger.debug("sparse_embedding_redis_hit", text_preview=text[:30])
                # Populate short-term cache for subsequent calls
                self._short_term_cache.set(cache_key, cached)
                return SparseVector(
                    indices=cached.get("indices", []),
                    values=cached.get("values", [])
                )

        # Generate embedding
        sparse = self.get_sparse_embedding(text)

        # Cache result
        if sparse.indices:
            sparse_dict = sparse.to_dict()
            # Always cache to short-term (fast)
            self._short_term_cache.set(cache_key, sparse_dict)
            # Cache to Redis if available
            if self._cache:
                await self._cache.set(cache_key, sparse_dict)
            logger.debug("sparse_embedding_cached", text_preview=text[:30])

        return sparse

    async def async_get_embeddings(self, text: str) -> Tuple[Optional[List[float]], SparseVector]:
        """Async wrapper for both embeddings with caching

        Returns:
            Tuple of (dense_vector or None, sparse_vector)
        """
        dense = await self.async_get_dense_embedding(text)
        sparse = await self.async_get_sparse_embedding(text)
        return dense, sparse

    def is_ready(self) -> bool:
        """Check if embedding service is ready"""
        has_dense = self._dense_model is not None or self._use_onnx
        has_sparse = self._sparse_model is not None
        return self._initialized and (has_dense or has_sparse)

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get short-term cache statistics."""
        return self._short_term_cache.get_stats()

    async def close(self):
        """
        Close embedding service and release resources.

        Unloads models from memory and calls gc.collect() to free memory.
        """
        import gc

        # Clear short-term cache
        self._short_term_cache.clear()

        # Close Redis cache if initialized
        if self._cache is not None:
            try:
                await self._cache.close()
            except Exception as e:
                logger.debug("cache_close_failed", error=str(e))
            self._cache = None
            self._cache_initialized = False

        # Clear dense model
        if self._dense_model is not None:
            del self._dense_model
            self._dense_model = None

        # Clear ONNX session and tokenizer
        if self._onnx_session is not None:
            del self._onnx_session
            self._onnx_session = None
        if self._onnx_tokenizer is not None:
            del self._onnx_tokenizer
            self._onnx_tokenizer = None
        self._use_onnx = False

        # Clear sparse model
        if self._sparse_model is not None:
            del self._sparse_model
            self._sparse_model = None

        self._initialized = False

        # Force garbage collection to free memory
        gc.collect()
        logger.info("embedding_service_closed")


# Global embedding service instance
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Get or create global EmbeddingService instance"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


async def reset_embedding_service() -> None:
    """Reset the global embedding service for test isolation."""
    global _embedding_service
    if _embedding_service is not None:
        await _embedding_service.close()
        _embedding_service = None
