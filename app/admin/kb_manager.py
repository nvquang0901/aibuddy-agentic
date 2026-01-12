"""
KB Manager
Knowledge Base management for admin interface with Redis caching
"""
import hashlib
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
import structlog
import httpx

try:
    from resource_optimization.cache import Cache, CacheConfig, CacheBackend
    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False

logger = structlog.get_logger(__name__)


import os


def _get_mcp_kb_url() -> str:
    """Get MCP KB URL from environment variable."""
    return os.getenv("MCP_GATEWAY_URL", "http://mcp-gateway:8001")


# Configuration - loaded from environment
MCP_KB_URL = _get_mcp_kb_url()


class KBCollection(BaseModel):
    """Knowledge Base collection"""
    id: str
    name: str
    description: str = ""
    document_count: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KBDocument(BaseModel):
    """Knowledge Base document"""
    id: str
    collection_id: str
    title: str
    content: str = ""
    content_type: str = "text"  # text, markdown, pdf
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SearchResult(BaseModel):
    """Search result from KB"""
    document_id: str
    collection_id: str
    title: str
    content_preview: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KBManager:
    """
    Knowledge Base Manager for admin interface.

    Provides functionality to:
    - View collections and documents
    - Upload new documents
    - Delete documents
    - Test search queries

    Features:
    - Redis caching for API responses (TTL: 5 min for collections, 1 min for search)

    Usage:
        manager = KBManager()
        collections = await manager.list_collections()
        results = await manager.search("query", collection_id)
    """

    # Cache TTL settings
    CACHE_TTL_COLLECTIONS = 300  # 5 minutes
    CACHE_TTL_SEARCH = 60  # 1 minute

    def __init__(self, mcp_url: str = MCP_KB_URL, redis_url: str = None):
        """
        Initialize KB manager.

        Args:
            mcp_url: MCP tools service URL
            redis_url: Redis URL for caching
        """
        self.mcp_url = mcp_url
        self.redis_url = redis_url
        self._http_client: Optional[httpx.AsyncClient] = None
        self._cache: Optional[Any] = None
        self._cache_initialized = False

    async def _init_cache(self):
        """Initialize cache backend"""
        if self._cache_initialized:
            return

        if not CACHE_AVAILABLE:
            self._cache_initialized = True
            return

        try:
            import os
            redis_url = self.redis_url or os.getenv("REDIS_URL")

            cache_config = CacheConfig(
                backend=CacheBackend.REDIS if redis_url else CacheBackend.MEMORY,
                default_ttl_seconds=self.CACHE_TTL_COLLECTIONS,
                redis_url=redis_url,
                redis_prefix="kb:",
                max_size=1000,
            )
            self._cache = Cache(cache_config)
            await self._cache.initialize()
            logger.info("kb_cache_initialized", backend=cache_config.backend.value)
        except Exception as e:
            logger.warning("kb_cache_init_failed", error=str(e))
            self._cache = None

        self._cache_initialized = True

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client"""
        if self._http_client is None:
            from ..main import get_app_config
            timeout = get_app_config().http_timeout_kb
            self._http_client = httpx.AsyncClient(timeout=timeout)
        return self._http_client

    async def close(self):
        """Close HTTP client and cache"""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
        if self._cache:
            await self._cache.close()
            self._cache = None

    # ==================== Collections ====================

    async def list_collections(self) -> List[KBCollection]:
        """
        List all KB collections with caching.

        Returns:
            List of KBCollection
        """
        await self._init_cache()

        # Check cache first
        cache_key = "collections:list"
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached:
                logger.debug("kb_collections_cache_hit")
                return [KBCollection(**c) for c in cached]

        try:
            client = await self._get_client()
            response = await client.get(f"{self.mcp_url}/kb/collections")
            response.raise_for_status()

            data = response.json()
            collections = data.get("collections", [])

            # Cache the result
            if self._cache and collections:
                await self._cache.set(cache_key, collections, self.CACHE_TTL_COLLECTIONS)

            return [KBCollection(**c) for c in collections]

        except Exception as e:
            logger.error("kb_list_collections_error", error=str(e))
            # Return mock data if MCP not available
            return [
                KBCollection(
                    id="math-kb",
                    name="Toán học",
                    description="Knowledge base cho môn Toán",
                    document_count=150
                ),
                KBCollection(
                    id="physics-kb",
                    name="Vật lý",
                    description="Knowledge base cho môn Vật lý",
                    document_count=120
                ),
            ]

    async def get_collection(self, collection_id: str) -> Optional[KBCollection]:
        """
        Get a specific collection.

        Args:
            collection_id: Collection ID

        Returns:
            KBCollection or None
        """
        try:
            client = await self._get_client()
            response = await client.get(f"{self.mcp_url}/kb/collections/{collection_id}")
            response.raise_for_status()

            return KBCollection(**response.json())

        except Exception as e:
            logger.error("kb_get_collection_error", collection_id=collection_id, error=str(e))
            return None

    async def create_collection(
        self,
        name: str,
        description: str = "",
        metadata: Dict[str, Any] = None
    ) -> Optional[KBCollection]:
        """
        Create a new collection.

        Args:
            name: Collection name
            description: Collection description
            metadata: Additional metadata

        Returns:
            Created KBCollection or None
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.mcp_url}/kb/collections",
                json={
                    "name": name,
                    "description": description,
                    "metadata": metadata or {},
                }
            )
            response.raise_for_status()

            logger.info("kb_collection_created", name=name)
            return KBCollection(**response.json())

        except Exception as e:
            logger.error("kb_create_collection_error", name=name, error=str(e))
            return None

    async def delete_collection(self, collection_id: str) -> bool:
        """
        Delete a collection.

        Args:
            collection_id: Collection ID

        Returns:
            True if deleted successfully
        """
        try:
            client = await self._get_client()
            response = await client.delete(f"{self.mcp_url}/kb/collections/{collection_id}")
            response.raise_for_status()

            logger.info("kb_collection_deleted", collection_id=collection_id)
            return True

        except Exception as e:
            logger.error("kb_delete_collection_error", collection_id=collection_id, error=str(e))
            return False

    # ==================== Documents ====================

    async def list_documents(
        self,
        collection_id: str,
        limit: int = 50,
        offset: int = 0
    ) -> List[KBDocument]:
        """
        List documents in a collection.

        Args:
            collection_id: Collection ID
            limit: Maximum documents to return
            offset: Pagination offset

        Returns:
            List of KBDocument
        """
        try:
            client = await self._get_client()
            response = await client.get(
                f"{self.mcp_url}/kb/collections/{collection_id}/documents",
                params={"limit": limit, "offset": offset}
            )
            response.raise_for_status()

            data = response.json()
            return [KBDocument(**d) for d in data.get("documents", [])]

        except Exception as e:
            logger.error("kb_list_documents_error", collection_id=collection_id, error=str(e))
            return []

    async def upload_document(
        self,
        collection_id: str,
        title: str,
        content: str,
        content_type: str = "text",
        metadata: Dict[str, Any] = None
    ) -> Optional[KBDocument]:
        """
        Upload a new document.

        Args:
            collection_id: Target collection ID
            title: Document title
            content: Document content
            content_type: Content type (text, markdown)
            metadata: Additional metadata

        Returns:
            Created KBDocument or None
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.mcp_url}/kb/collections/{collection_id}/documents",
                json={
                    "title": title,
                    "content": content,
                    "content_type": content_type,
                    "metadata": metadata or {},
                }
            )
            response.raise_for_status()

            logger.info(
                "kb_document_uploaded",
                collection_id=collection_id,
                title=title
            )
            return KBDocument(**response.json())

        except Exception as e:
            logger.error("kb_upload_document_error", title=title, error=str(e))
            return None

    async def delete_document(
        self,
        collection_id: str,
        document_id: str
    ) -> bool:
        """
        Delete a document.

        Args:
            collection_id: Collection ID
            document_id: Document ID

        Returns:
            True if deleted successfully
        """
        try:
            client = await self._get_client()
            response = await client.delete(
                f"{self.mcp_url}/kb/collections/{collection_id}/documents/{document_id}"
            )
            response.raise_for_status()

            logger.info(
                "kb_document_deleted",
                collection_id=collection_id,
                document_id=document_id
            )
            return True

        except Exception as e:
            logger.error("kb_delete_document_error", document_id=document_id, error=str(e))
            return False

    # ==================== Search ====================

    async def search(
        self,
        query: str,
        collection_id: Optional[str] = None,
        limit: int = 10
    ) -> List[SearchResult]:
        """
        Search across KB with caching.

        Args:
            query: Search query
            collection_id: Optional collection to search in
            limit: Maximum results

        Returns:
            List of SearchResult
        """
        await self._init_cache()

        # Generate cache key
        cache_key = f"search:{hashlib.sha256(f'{query}:{collection_id}:{limit}'.encode()).hexdigest()[:16]}"

        # Check cache first
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached:
                logger.debug("kb_search_cache_hit", query=query[:30])
                return [SearchResult(**r) for r in cached]

        try:
            client = await self._get_client()

            params = {"query": query, "limit": limit}
            if collection_id:
                params["collection_id"] = collection_id

            response = await client.get(
                f"{self.mcp_url}/kb/search",
                params=params
            )
            response.raise_for_status()

            data = response.json()
            results = data.get("results", [])

            # Cache the result
            if self._cache and results:
                await self._cache.set(cache_key, results, self.CACHE_TTL_SEARCH)

            return [SearchResult(**r) for r in results]

        except Exception as e:
            logger.error("kb_search_error", query=query, error=str(e))
            return []

    async def test_search(
        self,
        query: str,
        collection_id: str,
        expected_doc_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Test search functionality.

        Args:
            query: Test query
            collection_id: Collection to search
            expected_doc_id: Expected document ID in results

        Returns:
            Test results with match info
        """
        results = await self.search(query, collection_id, limit=5)

        found = False
        rank = -1
        if expected_doc_id:
            for i, r in enumerate(results):
                if r.document_id == expected_doc_id:
                    found = True
                    rank = i + 1
                    break

        return {
            "query": query,
            "collection_id": collection_id,
            "results_count": len(results),
            "results": [r.model_dump() for r in results],
            "expected_found": found,
            "expected_rank": rank if found else None,
        }


# Global manager instance
_kb_manager: Optional[KBManager] = None


def get_kb_manager() -> KBManager:
    """Get or create global KB manager instance"""
    global _kb_manager
    if _kb_manager is None:
        _kb_manager = KBManager()
    return _kb_manager


async def reset_kb_manager() -> None:
    """Reset the global KB manager for test isolation."""
    global _kb_manager
    if _kb_manager is not None:
        await _kb_manager.close()
        _kb_manager = None
