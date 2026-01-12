"""
Configuration for Search KB MCP Tools
"""
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SearchKBConfig(BaseSettings):
    """Configuration settings for Search KB service"""

    # Qdrant settings
    qdrant_host: str = Field(
        default="http://localhost",
        validation_alias=AliasChoices("QDRANT_HOST", "qdrant_host")
    )
    qdrant_port: int = Field(
        default=6333,
        validation_alias=AliasChoices("QDRANT_PORT", "qdrant_port")
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QDRANT_API_KEY", "qdrant_api_key")
    )
    prefer_grpc: bool = Field(
        default=True,
        validation_alias=AliasChoices("QDRANT_PREFER_GRPC", "qdrant_prefer_grpc")
    )

    @property
    def qdrant_url(self) -> str:
        """Build Qdrant URL from host and port."""
        host = self.qdrant_host.rstrip('/')
        if not host.startswith('http'):
            host = f"http://{host}"
        return f"{host}:{self.qdrant_port}"

    # Dense embedding model settings
    dense_model_path: str = Field(
        default="/app/src/models/Vietnamese_Embedding",
        validation_alias=AliasChoices("DENSE_MODEL_PATH", "dense_model_path")
    )
    onnx_model_path: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("ONNX_MODEL_PATH", "onnx_model_path"),
        description="Path to ONNX model (if None, derives from dense_model_path)"
    )
    dense_model_name: str = Field(
        default="AITeamVN/Vietnamese_Embedding",
        validation_alias=AliasChoices("DENSE_MODEL_NAME", "dense_model_name")
    )
    embedding_dimension: int = Field(
        default=768,
        description="Dimension of dense embeddings"
    )

    # Sparse embedding model settings
    sparse_model_name: str = Field(
        default="Qdrant/bm25",
        validation_alias=AliasChoices("SPARSE_MODEL_NAME", "sparse_model_name")
    )

    # Search defaults
    default_top_k: int = Field(
        default=5,
        description="Default number of results to return"
    )
    dense_limit: int = Field(
        default=15,
        description="Number of results to prefetch for dense search"
    )
    sparse_limit: int = Field(
        default=10,
        description="Number of results to prefetch for sparse search (increased for balanced RRF)"
    )

    # QA Bank search limits
    qa_dense_limit: int = Field(
        default=4,
        description="Dense limit for QA bank search"
    )
    qa_sparse_limit: int = Field(
        default=8,
        description="Sparse limit for QA bank search"
    )

    # Summary search settings
    max_summaries: int = Field(
        default=2,
        description="Maximum summaries to return per query"
    )
    summary_collection: str = Field(
        default="summary_collection",
        validation_alias=AliasChoices("SUMMARY_COLLECTION", "summary_collection")
    )

    # Model loading settings
    model_cache_dir: str = Field(
        default="/app/src/models/cache",
        validation_alias=AliasChoices("MODEL_CACHE_DIR", "model_cache_dir")
    )
    use_gpu: bool = Field(
        default=False,
        validation_alias=AliasChoices("USE_GPU", "use_gpu")
    )

    # Performance settings
    search_timeout: float = Field(
        default=5.0,
        description="Search timeout in seconds"
    )
    embedding_timeout: float = Field(
        default=2.0,
        description="Embedding timeout in seconds"
    )

    # Circuit breaker settings
    circuit_breaker_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("CIRCUIT_BREAKER_ENABLED", "circuit_breaker_enabled"),
        description="Enable circuit breaker for Qdrant connections"
    )
    circuit_breaker_failure_threshold: int = Field(
        default=5,
        description="Number of failures before opening circuit"
    )
    circuit_breaker_recovery_timeout: float = Field(
        default=30.0,
        description="Seconds to wait before attempting recovery"
    )
    circuit_breaker_half_open_max_calls: int = Field(
        default=3,
        description="Max calls allowed in half-open state"
    )

    # Embedding cache settings
    embedding_cache_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("EMBEDDING_CACHE_ENABLED", "embedding_cache_enabled"),
        description="Enable embedding cache"
    )
    embedding_cache_ttl: int = Field(
        default=86400,  # 24 hours
        validation_alias=AliasChoices("EMBEDDING_CACHE_TTL", "embedding_cache_ttl"),
        description="Embedding cache TTL in seconds"
    )
    redis_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("REDIS_URL", "redis_url"),
        description="Redis URL for caching"
    )

    # Reranker settings
    reranker_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("RERANKER_ENABLED", "reranker_enabled"),
        description="Enable cross-encoder reranking for improved precision"
    )
    reranker_model_name: str = Field(
        default="BAAI/bge-reranker-base",
        validation_alias=AliasChoices("RERANKER_MODEL_NAME", "reranker_model_name"),
        description="Cross-encoder model for reranking (BAAI/bge-reranker-base recommended for Vietnamese)"
    )
    reranker_model_path: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("RERANKER_MODEL_PATH", "reranker_model_path"),
        description="Local path to reranker model"
    )
    reranker_top_k: int = Field(
        default=5,
        validation_alias=AliasChoices("RERANKER_TOP_K", "reranker_top_k"),
        description="Number of results after reranking"
    )
    reranker_batch_size: int = Field(
        default=16,
        validation_alias=AliasChoices("RERANKER_BATCH_SIZE", "reranker_batch_size"),
        description="Batch size for reranker inference"
    )
    reranker_max_length: int = Field(
        default=512,
        validation_alias=AliasChoices("RERANKER_MAX_LENGTH", "reranker_max_length"),
        description="Maximum sequence length for reranker"
    )
    reranker_score_threshold: float = Field(
        default=0.0,
        validation_alias=AliasChoices("RERANKER_SCORE_THRESHOLD", "reranker_score_threshold"),
        description="Minimum reranker score threshold"
    )
    reranker_original_weight: float = Field(
        default=0.3,
        validation_alias=AliasChoices("RERANKER_ORIGINAL_WEIGHT", "reranker_original_weight"),
        description="Weight for original score in combined reranking score (0.0-1.0)"
    )
    reranker_rerank_weight: float = Field(
        default=0.7,
        validation_alias=AliasChoices("RERANKER_RERANK_WEIGHT", "reranker_rerank_weight"),
        description="Weight for reranker score in combined reranking score (0.0-1.0)"
    )
    reranker_pool_multiplier: int = Field(
        default=3,
        validation_alias=AliasChoices("RERANKER_POOL_MULTIPLIER", "reranker_pool_multiplier"),
        description="Multiplier for reranking pool size (pool_size = top_k * multiplier)"
    )
    reranker_timeout: float = Field(
        default=10.0,
        validation_alias=AliasChoices("RERANKER_TIMEOUT", "reranker_timeout"),
        description="Timeout for reranker operations in seconds"
    )

    # Dense dimension for collection creation
    dense_dimension: int = Field(
        default=768,
        validation_alias=AliasChoices("DENSE_DIMENSION", "dense_dimension"),
        description="Dimension of dense vectors for collection creation"
    )

    # Query Expansion settings
    query_expansion_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("QUERY_EXPANSION_ENABLED", "query_expansion_enabled"),
        description="Enable query expansion with Vietnamese synonyms"
    )
    query_expansion_max_terms: int = Field(
        default=3,
        validation_alias=AliasChoices("QUERY_EXPANSION_MAX_TERMS", "query_expansion_max_terms"),
        description="Maximum synonym expansions per word"
    )
    query_expansion_min_weight: float = Field(
        default=0.5,
        validation_alias=AliasChoices("QUERY_EXPANSION_MIN_WEIGHT", "query_expansion_min_weight"),
        description="Minimum weight for expanded terms"
    )

    # Embedding batch settings
    embedding_batch_size: int = Field(
        default=32,
        validation_alias=AliasChoices("EMBEDDING_BATCH_SIZE", "embedding_batch_size"),
        description="Batch size for embedding generation"
    )

    # Semantic Cache settings
    semantic_cache_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("SEMANTIC_CACHE_ENABLED", "semantic_cache_enabled"),
        description="Enable semantic caching for search results"
    )
    semantic_cache_max_size: int = Field(
        default=1000,
        validation_alias=AliasChoices("SEMANTIC_CACHE_MAX_SIZE", "semantic_cache_max_size"),
        description="Maximum cache entries"
    )
    semantic_cache_threshold: float = Field(
        default=0.95,
        validation_alias=AliasChoices("SEMANTIC_CACHE_THRESHOLD", "semantic_cache_threshold"),
        description="Similarity threshold for semantic cache hit"
    )
    semantic_cache_ttl: float = Field(
        default=3600.0,
        validation_alias=AliasChoices("SEMANTIC_CACHE_TTL", "semantic_cache_ttl"),
        description="Cache TTL in seconds"
    )

    # QA Bank Threshold settings (matching aibuddy-ai)
    qa_base_threshold: float = Field(
        default=0.82,
        validation_alias=AliasChoices("QA_BASE_THRESHOLD", "qa_base_threshold"),
        description="Base threshold for QA bank matching"
    )
    qa_min_threshold: float = Field(
        default=0.7,
        validation_alias=AliasChoices("QA_MIN_THRESHOLD", "qa_min_threshold"),
        description="Minimum threshold for QA bank matching"
    )
    qa_max_threshold: float = Field(
        default=0.9,
        validation_alias=AliasChoices("QA_MAX_THRESHOLD", "qa_max_threshold"),
        description="Maximum threshold for QA bank matching"
    )
    qa_short_query_words: int = Field(
        default=20,
        validation_alias=AliasChoices("QA_SHORT_QUERY_WORDS", "qa_short_query_words"),
        description="Word count threshold for short queries (<=20 words)"
    )
    qa_adjustment_step: float = Field(
        default=0.02,
        validation_alias=AliasChoices("QA_ADJUSTMENT_STEP", "qa_adjustment_step"),
        description="Threshold adjustment step"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instance
_config: Optional[SearchKBConfig] = None


def get_config() -> SearchKBConfig:
    """Get or create global config instance"""
    global _config
    if _config is None:
        _config = SearchKBConfig()
    return _config


def reset_config() -> None:
    """Reset config singleton for test isolation."""
    global _config
    _config = None
