"""Tool search functionality via MCP Gateway.

Routes through MCP Gateway for centralized tool access.
"""

import json
import logging
import time
from typing import List, Optional, Any, Dict

import httpx

# MCP SDK import for proper session handling
try:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    MCP_SDK_AVAILABLE = True
except ImportError:
    MCP_SDK_AVAILABLE = False

from agent_tutor.retrieval.config import RetrievalConfig
from agent_tutor.retrieval.models import ToolDocument, SearchResult, RetrievalResult

logger = logging.getLogger(__name__)


class ToolSearch:
    """Search for relevant tools via MCP Gateway.

    This class delegates search operations through MCP Gateway
    which provides centralized access to all MCP tools.
    """

    def __init__(self, config: Optional[RetrievalConfig] = None):
        """Initialize tool search.

        Args:
            config: Retrieval configuration
        """
        self.config = config or RetrievalConfig()
        self._http_client: Optional[httpx.AsyncClient] = None
        self._initialized = False

    def _get_gateway_url(self) -> str:
        """Get MCP Gateway URL from config."""
        return getattr(
            self.config,
            'mcp_gateway_url',
            'http://mcp-gateway:8001'
        )

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client for health checks."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                base_url=self._get_gateway_url(),
                timeout=30.0
            )
        return self._http_client

    async def _call_mcp_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Call an MCP tool via MCP Gateway.

        Args:
            tool_name: Name of the MCP tool to call
            arguments: Tool arguments

        Returns:
            Parsed JSON result or None on error
        """
        if not MCP_SDK_AVAILABLE:
            logger.warning("MCP SDK not available")
            return None

        mcp_url = f"{self._get_gateway_url()}/mcp"

        try:
            async with streamablehttp_client(mcp_url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)

                    # Extract content from MCP result
                    if hasattr(result, 'content') and result.content:
                        for item in result.content:
                            if hasattr(item, 'text') and item.text:
                                try:
                                    return json.loads(item.text)
                                except json.JSONDecodeError:
                                    return {"text": item.text}

                    return None
        except Exception as e:
            logger.error(f"MCP tool {tool_name} error: {e}")
            return None

    async def initialize(self) -> None:
        """Initialize search components."""
        if self._initialized:
            return

        # Verify MCP Gateway is available
        try:
            client = await self._get_client()
            response = await client.get("/health")
            if response.status_code == 200:
                health = response.json()
                if health.get("status") == "healthy":
                    logger.info(
                        "Tool search initialized via MCP Gateway",
                        extra={"url": self._get_gateway_url()}
                    )
                    self._initialized = True
                    return

            logger.warning(
                "MCP Gateway unhealthy",
                extra={"status": response.status_code}
            )
        except Exception as e:
            logger.warning(
                f"MCP Gateway unavailable: {e}. "
                "Tool search will retry on each request."
            )

        self._initialized = True

    async def index_tool(self, tool: ToolDocument) -> int:
        """Index a single tool for search.

        Delegates to index_tools for batch processing.

        Args:
            tool: Tool document to index

        Returns:
            Number of tools indexed (1 if successful, 0 otherwise)
        """
        result = await self.index_tools([tool])
        return result

    async def index_tools(self, tools: List[ToolDocument]) -> int:
        """Index multiple tools via MCP tool_index.

        Args:
            tools: List of tool documents

        Returns:
            Total tools indexed
        """
        await self.initialize()

        if not tools:
            return 0

        try:
            # Convert ToolDocument to dict for MCP tool
            tools_data = [
                {
                    "tool_name": tool.tool_name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                    "examples": tool.examples,
                    "categories": tool.categories,
                }
                for tool in tools
            ]

            # Call via MCP Gateway
            result = await self._call_mcp_tool("tool_index", {
                "tools": tools_data,
                "collection": self.config.qdrant.collection_name,
            })

            if result and result.get("success"):
                indexed = result.get("indexed", 0)
                logger.info(
                    f"Indexed {indexed} tools via MCP Gateway",
                    extra={"collection": result.get("collection")}
                )
                return indexed
            else:
                logger.error(
                    f"Tool indexing failed: {result.get('error') if result else 'No result'}",
                    extra={"tools_count": len(tools)}
                )

        except Exception as e:
            logger.error(f"Tool indexing error: {e}")

        return 0

    async def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> RetrievalResult:
        """Search for relevant tools via MCP Gateway.

        Args:
            query: Search query
            top_k: Number of results
            score_threshold: Minimum score

        Returns:
            Retrieval result with matching tools
        """
        await self.initialize()

        start_time = time.time()
        results: List[SearchResult] = []

        try:
            # Call via MCP Gateway
            result = await self._call_mcp_tool("tool_search", {
                "query": query,
                "collection": self.config.qdrant.collection_name,
                "top_k": top_k or self.config.top_k,
                "score_threshold": score_threshold or self.config.score_threshold
            })

            if result:
                # Handle different result formats
                items = result.get("results", result) if isinstance(result, dict) else result
                if isinstance(items, list):
                    for item in items:
                        results.append(SearchResult(
                            tool_name=item.get("metadata", {}).get("tool_name", ""),
                            description=item.get("content", ""),
                            score=item.get("score", 0.0),
                            metadata=item.get("metadata", {})
                        ))

                logger.debug(
                    f"Tool search returned {len(results)} results",
                    extra={"query": query[:50]}
                )

        except Exception as e:
            logger.error(f"Tool search error: {e}")

        search_time = (time.time() - start_time) * 1000

        return RetrievalResult(
            query=query,
            results=results,
            total_found=len(results),
            search_time_ms=search_time,
        )

    async def remove_tool(self, tool_name: str) -> bool:
        """Remove tool from index via MCP Gateway.

        Args:
            tool_name: Tool name to remove

        Returns:
            True if removed successfully
        """
        await self.initialize()

        try:
            result = await self._call_mcp_tool("tool_remove", {
                "tool_name": tool_name,
                "collection": self.config.qdrant.collection_name
            })

            if result and result.get("success"):
                logger.info(f"Removed tool: {tool_name}")
                return True
            else:
                logger.error(f"Failed to remove tool: {result.get('error') if result else 'No result'}")

        except Exception as e:
            logger.error(f"Remove tool error: {e}")

        return False

    async def clear_index(self) -> None:
        """Clear all indexed tools via MCP Gateway."""
        await self.initialize()

        try:
            result = await self._call_mcp_tool("tool_clear_index", {
                "collection": self.config.qdrant.collection_name
            })

            if result and result.get("success"):
                logger.info(f"Cleared tools collection: {result.get('collection')}")
            else:
                logger.error(f"Failed to clear index: {result.get('error') if result else 'No result'}")

        except Exception as e:
            logger.error(f"Clear index error: {e}")

    def close(self) -> None:
        """Close search components."""
        if self._http_client:
            # Note: Can't await in sync close, use async context manager instead
            pass
        self._initialized = False

    async def aclose(self) -> None:
        """Async close for proper cleanup."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
        self._initialized = False
