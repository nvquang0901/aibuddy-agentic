"""MCP content tool client utilities."""

import json
import logging
import os
from typing import Any, Dict, Optional

# MCP SDK import for proper session handling
try:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    MCP_SDK_AVAILABLE = True
except ImportError:
    MCP_SDK_AVAILABLE = False

logger = logging.getLogger(__name__)

# MCP Gateway URL (centralized MCP routing)
MCP_GATEWAY_URL = os.getenv(
    "MCP_GATEWAY_URL",
    "http://mcp-gateway:8001"
)


async def call_mcp_content_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    mcp_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Call an MCP content tool via MCP Gateway.

    Uses MCP SDK's streamablehttp_client for proper session handling.
    Routes through MCP Gateway for centralized tool access.

    Args:
        tool_name: Tool name (fetch_book_pdf, fetch_practice_data, fetch_scorm_data)
        arguments: Tool arguments
        mcp_url: Optional MCP URL override (defaults to MCP Gateway)

    Returns:
        Tool result dict or None if service unavailable/error
    """
    if not MCP_SDK_AVAILABLE:
        logger.warning("MCP SDK not available, cannot call content tools")
        return None

    url = f"{mcp_url or MCP_GATEWAY_URL}/mcp"

    try:
        async with streamablehttp_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Call the tool
                result = await session.call_tool(tool_name, arguments)

                # Extract content from MCP result
                if hasattr(result, 'content') and result.content:
                    for item in result.content:
                        if hasattr(item, 'text') and item.text:
                            try:
                                return json.loads(item.text)
                            except json.JSONDecodeError:
                                logger.warning(
                                    f"MCP tool {tool_name} returned non-JSON: "
                                    f"{item.text[:100]}"
                                )
                                return {"text": item.text}

                logger.warning(f"MCP tool {tool_name} returned empty content")
                return None

    except Exception as e:
        logger.warning(f"MCP tool {tool_name} error: {e}")
        return None


def is_valid_content_result(result: Optional[Dict[str, Any]]) -> bool:
    """Check if MCP result contains valid content or clarification.

    MCP tools may return data with different structures:
    - With explicit 'found' field
    - With 'pdf_url' and 'data'/'pages' (theory/practice)
    - With 'type' field like 'btth' (practice) or 'lt' (theory)
    - With 'lms_data' (SCORM)
    - With 'reply' field for clarification questions (found=False but has reply)

    Args:
        result: MCP tool result

    Returns:
        True if result contains valid content or clarification
    """
    if not result:
        return False
    # Explicit found field
    if result.get("found"):
        return True
    # Has reply field (clarification question from tool)
    if result.get("reply"):
        return True
    # Has pdf_url with data or pages (theory/practice content)
    if result.get("pdf_url") and (result.get("data") or result.get("pages")):
        return True
    # Has type indicating content type (btth=practice, lt=theory)
    if result.get("type") in ("btth", "lt", "scorm"):
        return True
    # Has lms_data (SCORM)
    if result.get("lms_data"):
        return True
    return False


def is_clarification_request(result: Optional[Dict[str, Any]]) -> bool:
    """Check if result is a clarification request (needs follow-up).

    Args:
        result: MCP tool result

    Returns:
        True if result is asking for clarification (found=False with reply)
    """
    if not result:
        return False
    return result.get("found") is False and bool(result.get("reply"))
