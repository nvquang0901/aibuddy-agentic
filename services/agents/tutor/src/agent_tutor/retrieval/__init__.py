"""Tool retrieval module with RAG support.

This module now delegates search to tools-learning MCP service
for hybrid search (dense + sparse) with caching.
"""

from agent_tutor.retrieval.config import RetrievalConfig, QdrantConfig, EmbeddingConfig
from agent_tutor.retrieval.models import DocumentChunk, ToolDocument, SearchResult, RetrievalResult
from agent_tutor.retrieval.search import ToolSearch

# Legacy imports - kept for backward compatibility but deprecated
# These are no longer used by ToolSearch which now calls tools-learning service
try:
    from agent_tutor.retrieval.embedding import EmbeddingModel
    from agent_tutor.retrieval.chunking import TextChunker, chunk_tool_document
    from agent_tutor.retrieval.store import QdrantStore
except ImportError:
    EmbeddingModel = None
    TextChunker = None
    chunk_tool_document = None
    QdrantStore = None

__all__ = [
    # Config
    "RetrievalConfig",
    "QdrantConfig",
    "EmbeddingConfig",
    # Models
    "DocumentChunk",
    "ToolDocument",
    "SearchResult",
    "RetrievalResult",
    # Search (main entry point)
    "ToolSearch",
    # Legacy (deprecated - use tools-learning service directly)
    "EmbeddingModel",
    "TextChunker",
    "chunk_tool_document",
    "QdrantStore",
]
