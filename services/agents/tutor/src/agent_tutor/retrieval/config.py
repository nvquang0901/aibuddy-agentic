"""Tool retrieval configuration."""

from typing import Optional
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantConfig(BaseSettings):
    """Qdrant vector database configuration."""
    host: str = Field(
        default="http://localhost",
        validation_alias=AliasChoices("QDRANT_HOST", "qdrant_host"),
    )
    port: int = Field(
        default=6333,
        validation_alias=AliasChoices("QDRANT_PORT", "qdrant_port"),
    )
    collection_name: str = "mcp_tools"
    grpc_port: Optional[int] = None
    api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QDRANT_API_KEY", "qdrant_api_key"),
    )
    https: bool = False
    prefer_grpc: bool = Field(
        default=True,
        validation_alias=AliasChoices("QDRANT_PREFER_GRPC", "qdrant_prefer_grpc"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def url(self) -> str:
        """Build Qdrant URL from host and port."""
        host = self.host.rstrip('/')
        if not host.startswith('http'):
            host = f"http://{host}"
        return f"{host}:{self.port}"


class EmbeddingConfig(BaseSettings):
    """Embedding configuration."""
    model_name: str = Field(
        default="AITeamVN/Vietnamese_Embedding",
        validation_alias=AliasChoices("DENSE_MODEL_NAME", "dense_model_name"),
    )
    model_path: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DENSE_MODEL_PATH", "dense_model_path"),
    )
    dimension: int = Field(
        default=768,
        validation_alias=AliasChoices("EMBEDDING_DIMENSION", "embedding_dimension"),
    )
    batch_size: int = 32
    cache_dir: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MODEL_CACHE_DIR", "model_cache_dir"),
    )
    use_gpu: bool = Field(
        default=False,
        validation_alias=AliasChoices("USE_GPU", "use_gpu"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class RetrievalConfig(BaseSettings):
    """Tool retrieval configuration."""

    # MCP Gateway URL (centralized MCP routing)
    mcp_gateway_url: str = Field(
        default="http://mcp-gateway:8001",
        validation_alias=AliasChoices("MCP_GATEWAY_URL", "mcp_gateway_url"),
        description="URL of MCP Gateway for centralized tool access"
    )

    # Vector DB (used for collection name reference)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)

    # Embedding (kept for compatibility, but search uses tools-learning)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)

    # Search settings
    top_k: int = Field(
        default=5,
        validation_alias=AliasChoices("RETRIEVAL_TOP_K", "retrieval_top_k"),
    )
    score_threshold: float = Field(
        default=0.5,
        validation_alias=AliasChoices("RETRIEVAL_SCORE_THRESHOLD", "retrieval_score_threshold"),
    )
    rerank: bool = Field(
        default=False,
        validation_alias=AliasChoices("RETRIEVAL_RERANK", "retrieval_rerank"),
    )

    # Chunking (used for indexing)
    chunk_size: int = Field(
        default=500,
        validation_alias=AliasChoices("RETRIEVAL_CHUNK_SIZE", "retrieval_chunk_size"),
    )
    chunk_overlap: int = Field(
        default=50,
        validation_alias=AliasChoices("RETRIEVAL_CHUNK_OVERLAP", "retrieval_chunk_overlap"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
