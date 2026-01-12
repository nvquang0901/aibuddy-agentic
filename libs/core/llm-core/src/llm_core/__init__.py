"""LLM Core - Unified interface for LLM providers."""

from llm_core.config import LLMConfig, get_llm_config, reset_llm_config
from llm_core.core import LLMCore
from llm_core.models import Message, ChatResponse
from llm_core.embedding import (
    EmbeddingClient,
    EmbeddingConfig,
    get_embedding_client,
    get_embedding_config,
    reset_embedding_client,
)

__all__ = [
    # LLM Core
    "LLMCore",
    "LLMConfig",
    "get_llm_config",
    "reset_llm_config",
    "Message",
    "ChatResponse",
    # Embedding
    "EmbeddingClient",
    "EmbeddingConfig",
    "get_embedding_client",
    "get_embedding_config",
    "reset_embedding_client",
]
__version__ = "0.1.0"
