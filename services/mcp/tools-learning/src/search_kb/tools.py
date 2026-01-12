"""
MCP Tools Registration for Search KB
Registers all search KB tools with the MCP server
"""
from typing import Optional, List, Dict, Any
import structlog

try:
    from mcp.server import Server
    from mcp.types import Tool, TextContent
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

from .service import SearchKBService, get_search_kb_service
from .embeddings import get_embedding_service

logger = structlog.get_logger(__name__)

# Create MCP Server
if MCP_AVAILABLE:
    app = Server("mcp-search-kb")
else:
    app = None


def create_search_kb_tools(service: Optional[SearchKBService] = None):
    """
    Initialize Search KB tools.

    Note: MCP Server.tool() decorator is deprecated in newer MCP versions.
    All tools are now exposed via FastAPI endpoints in main.py instead.

    Args:
        service: Optional SearchKBService instance
    """
    # Tools are exposed via FastAPI endpoints, no MCP registration needed
    logger.info("search_kb_tools_available_via_fastapi", tools=[
        "kb_embed",
        "kb_search",
        "kb_search_summary",
        "kb_search_qa_bank",
        "kb_list_collections"
    ])


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Get tool definitions for registration"""
    return [
        {
            "name": "kb_embed",
            "description": "Generate dense and sparse embeddings for text",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to embed"
                    }
                },
                "required": ["text"]
            }
        },
        {
            "name": "kb_search",
            "description": "Search knowledge base using hybrid vector search",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject code (ttnt, vhnt, htlt, sd, block)"
                    },
                    "kb_id": {
                        "type": "integer",
                        "description": "Knowledge base ID"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results",
                        "default": 5
                    }
                },
                "required": ["query", "subject", "kb_id"]
            }
        },
        {
            "name": "kb_search_summary",
            "description": "Search lesson summaries by class and lesson",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "class_num": {
                        "type": "integer",
                        "description": "Class number (1-12). Defaults to 12 if not provided.",
                        "default": 12
                    },
                    "lesson_num": {
                        "type": "integer",
                        "description": "Optional lesson number"
                    },
                    "subject": {
                        "type": "string",
                        "description": "Optional subject filter"
                    }
                },
                "required": []
            }
        },
        {
            "name": "kb_search_qa_bank",
            "description": "Search QA bank for similar questions",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "collection": {
                        "type": "string",
                        "description": "QA collection name"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results",
                        "default": 5
                    }
                },
                "required": ["query", "collection"]
            }
        },
        {
            "name": "kb_list_collections",
            "description": "List available knowledge base collections",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prefix": {
                        "type": "string",
                        "description": "Optional prefix filter"
                    }
                },
                "required": []
            }
        }
    ]
