"""Vector store using Qdrant."""

import logging
from typing import List, Optional, Dict, Any
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from agent_tutor.retrieval.config import QdrantConfig
from agent_tutor.retrieval.models import DocumentChunk, SearchResult

logger = logging.getLogger(__name__)


class QdrantStore:
    """Vector store using Qdrant."""

    def __init__(self, config: Optional[QdrantConfig] = None):
        """Initialize store.

        Args:
            config: Qdrant configuration
        """
        self.config = config or QdrantConfig()
        self._client: Optional[QdrantClient] = None

    async def connect(self, dimension: int = 768) -> None:
        """Connect to Qdrant and ensure collection exists.

        Args:
            dimension: Vector dimension (default: 768 for Vietnamese_Embedding)
        """
        logger.info(f"Connecting to Qdrant at {self.config.host}:{self.config.port}")

        self._client = QdrantClient(
            host=self.config.host,
            port=self.config.port,
            grpc_port=self.config.grpc_port,
            api_key=self.config.api_key,
            https=self.config.https,
        )

        # Create collection if not exists
        collections = self._client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.config.collection_name not in collection_names:
            self._client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=dimension,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )
            logger.info(f"Created collection: {self.config.collection_name}")

    async def insert(self, chunks: List[DocumentChunk]) -> int:
        """Insert document chunks.

        Args:
            chunks: Chunks with embeddings

        Returns:
            Number of inserted points
        """
        if not self._client:
            raise RuntimeError("Not connected to Qdrant")

        points = []
        for chunk in chunks:
            if chunk.embedding:
                points.append(qdrant_models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=chunk.embedding,
                    payload={
                        "content": chunk.content,
                        "chunk_id": chunk.id,
                        **chunk.metadata,
                    },
                ))

        if points:
            self._client.upsert(
                collection_name=self.config.collection_name,
                points=points,
            )
            logger.info(f"Inserted {len(points)} points")

        return len(points)

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: float = 0.5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for similar documents.

        Args:
            query_embedding: Query vector
            top_k: Number of results
            score_threshold: Minimum score
            filter_dict: Optional filters

        Returns:
            List of search results
        """
        if not self._client:
            raise RuntimeError("Not connected to Qdrant")

        # Build filter
        query_filter = None
        if filter_dict:
            conditions = []
            for key, value in filter_dict.items():
                conditions.append(qdrant_models.FieldCondition(
                    key=key,
                    match=qdrant_models.MatchValue(value=value),
                ))
            if conditions:
                query_filter = qdrant_models.Filter(must=conditions)

        results = self._client.search(
            collection_name=self.config.collection_name,
            query_vector=query_embedding,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=query_filter,
        )

        return [
            SearchResult(
                tool_name=r.payload.get("tool_name", ""),
                description=r.payload.get("content", ""),
                score=r.score,
                metadata=r.payload,
            )
            for r in results
        ]

    async def delete_by_tool(self, tool_name: str) -> int:
        """Delete all points for a tool.

        Args:
            tool_name: Tool name

        Returns:
            Number of deleted points
        """
        if not self._client:
            raise RuntimeError("Not connected to Qdrant")

        result = self._client.delete(
            collection_name=self.config.collection_name,
            points_selector=qdrant_models.FilterSelector(
                filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="tool_name",
                            match=qdrant_models.MatchValue(value=tool_name),
                        )
                    ]
                )
            ),
        )

        return result.status == "ok"

    async def clear(self) -> None:
        """Clear all data from collection."""
        if not self._client:
            raise RuntimeError("Not connected to Qdrant")

        self._client.delete_collection(self.config.collection_name)
        logger.info(f"Cleared collection: {self.config.collection_name}")

    def close(self) -> None:
        """Close connection."""
        if self._client:
            self._client.close()
            self._client = None
