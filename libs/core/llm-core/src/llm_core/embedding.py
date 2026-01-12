"""Embedding Client - Unified interface for embedding providers.

Provides embedding generation with support for multiple providers:
- OpenAI (text-embedding-3-small, text-embedding-ada-002)
- HuggingFace (sentence-transformers models)

Implements EmbeddingProtocol for use with SemanticMemory.
"""

import logging
import os
from typing import List, Literal, Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class EmbeddingConfig(BaseSettings):
    """Configuration for embedding providers.

    Environment Variables:
        EMBEDDINGS_PROVIDER: Provider (openai or huggingface)
        EMBEDDING_MODEL: Model name
        EMBEDDING_DIMENSION: Embedding dimension
        OPENAI_API_KEY: OpenAI API key (for openai provider)
        OPENAI_EMBEDDINGS_MODEL: OpenAI embedding model name
    """

    provider: Literal["openai", "huggingface"] = Field(
        default="openai",
        validation_alias=AliasChoices("EMBEDDINGS_PROVIDER", "embeddings_provider"),
        description="Embedding provider to use",
    )
    model: str = Field(
        default="text-embedding-3-small",
        validation_alias=AliasChoices("EMBEDDING_MODEL", "embedding_model"),
        description="Model name for embeddings",
    )
    openai_model: str = Field(
        default="text-embedding-3-small",
        validation_alias=AliasChoices("OPENAI_EMBEDDINGS_MODEL", "openai_embeddings_model"),
        description="OpenAI embedding model name",
    )
    dimension: int = Field(
        default=768,
        validation_alias=AliasChoices("EMBEDDING_DIMENSION", "embedding_dimension"),
        description="Embedding dimension",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "openai_api_key"),
        description="OpenAI API key",
    )
    openai_api_base: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_BASE", "openai_api_base"),
        description="OpenAI API base URL",
    )
    cache_dir: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MODEL_CACHE_DIR", "model_cache_dir"),
        description="Model cache directory for HuggingFace",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class EmbeddingClient:
    """Unified embedding client supporting multiple providers.

    Implements EmbeddingProtocol for use with SemanticMemory.

    Example:
        config = EmbeddingConfig()
        client = EmbeddingClient(config)
        await client.initialize()

        # Get single embedding
        embedding = await client.embed("Hello world")

        # Get batch embeddings
        embeddings = await client.embed_batch(["Hello", "World"])

        await client.close()
    """

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        """Initialize embedding client.

        Args:
            config: Embedding configuration
        """
        self.config = config or EmbeddingConfig()
        self._client = None
        self._model = None
        self._initialized = False

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self.config.dimension

    async def initialize(self) -> None:
        """Initialize the embedding client based on provider."""
        if self._initialized:
            return

        if self.config.provider == "openai":
            await self._init_openai()
        elif self.config.provider == "huggingface":
            await self._init_huggingface()
        else:
            raise ValueError(f"Unknown provider: {self.config.provider}")

        self._initialized = True
        logger.info(
            f"EmbeddingClient initialized: {self.config.provider}/{self.config.model} "
            f"(dim={self.dimension})"
        )

    async def _init_openai(self) -> None:
        """Initialize OpenAI embedding client."""
        try:
            from openai import AsyncOpenAI

            kwargs = {"api_key": self.config.openai_api_key}
            if self.config.openai_api_base:
                kwargs["base_url"] = self.config.openai_api_base

            self._client = AsyncOpenAI(**kwargs)
            logger.info(f"OpenAI embedding client initialized: {self.config.openai_model}")

        except ImportError:
            raise ImportError("openai package is required for OpenAI embeddings")

    async def _init_huggingface(self) -> None:
        """Initialize HuggingFace embedding model."""
        try:
            from sentence_transformers import SentenceTransformer

            model_kwargs = {}
            if self.config.cache_dir:
                model_kwargs["cache_folder"] = self.config.cache_dir

            self._model = SentenceTransformer(
                self.config.model,
                **model_kwargs,
            )
            logger.info(f"HuggingFace embedding model loaded: {self.config.model}")

        except ImportError:
            raise ImportError(
                "sentence-transformers package is required for HuggingFace embeddings"
            )

    async def embed(self, text: str) -> List[float]:
        """Get embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        if not self._initialized:
            await self.initialize()

        if self.config.provider == "openai":
            return await self._embed_openai(text)
        else:
            return await self._embed_huggingface(text)

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        if not self._initialized:
            await self.initialize()

        if self.config.provider == "openai":
            return await self._embed_batch_openai(texts)
        else:
            return await self._embed_batch_huggingface(texts)

    async def _embed_openai(self, text: str) -> List[float]:
        """Get embedding using OpenAI."""
        response = await self._client.embeddings.create(
            model=self.config.openai_model,
            input=text,
        )
        return response.data[0].embedding

    async def _embed_batch_openai(self, texts: List[str]) -> List[List[float]]:
        """Get batch embeddings using OpenAI."""
        response = await self._client.embeddings.create(
            model=self.config.openai_model,
            input=texts,
        )
        # Sort by index to maintain order
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]

    async def _embed_huggingface(self, text: str) -> List[float]:
        """Get embedding using HuggingFace model."""
        import asyncio

        # Run in executor since sentence-transformers is synchronous
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self._model.encode(text, convert_to_numpy=True).tolist(),
        )
        return embedding

    async def _embed_batch_huggingface(self, texts: List[str]) -> List[List[float]]:
        """Get batch embeddings using HuggingFace model."""
        import asyncio

        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._model.encode(texts, convert_to_numpy=True).tolist(),
        )
        return embeddings

    async def close(self) -> None:
        """Close the embedding client."""
        self._client = None
        self._model = None
        self._initialized = False
        logger.info("EmbeddingClient closed")


# Singleton instance
_embedding_client: Optional[EmbeddingClient] = None


def get_embedding_config() -> EmbeddingConfig:
    """Get embedding config."""
    return EmbeddingConfig()


async def get_embedding_client(
    config: Optional[EmbeddingConfig] = None,
) -> EmbeddingClient:
    """Get or create embedding client singleton.

    Args:
        config: Optional config override

    Returns:
        Initialized EmbeddingClient
    """
    global _embedding_client

    if _embedding_client is None:
        _embedding_client = EmbeddingClient(config)
        await _embedding_client.initialize()

    return _embedding_client


def reset_embedding_client() -> None:
    """Reset embedding client singleton (for testing)."""
    global _embedding_client
    _embedding_client = None
