"""Retrieval data models."""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Document chunk for embedding."""
    id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None


class ToolDocument(BaseModel):
    """Tool document for indexing."""
    tool_name: str
    description: str
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    examples: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)


class SearchResult(BaseModel):
    """Search result from retrieval."""
    tool_name: str
    description: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Complete retrieval result."""
    query: str
    results: List[SearchResult] = Field(default_factory=list)
    total_found: int = 0
    search_time_ms: float = 0.0
