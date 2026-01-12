"""Execute node for HTLT agent (KB-only mode) with Memory integration."""

import ast
import json
import time
from typing import Any, Dict, Optional

from agent_htlt.agent.state import HTLTLoopState
from agent_htlt.agent.context import AgentContext
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.nodes.execute")


async def execute_node(state: HTLTLoopState) -> Dict[str, Any]:
    """Execute node: Execute the pending action (KB-only mode).

    In KB-only mode, this is usually just a KB search.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates (execution tracked in observations)
    """
    logger.debug("=" * 40)
    logger.debug("[EXECUTE NODE] Starting...")

    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    if context is None or context.mcp_client is None:
        logger.debug("[EXECUTE NODE] ERROR: MCP client not configured in context")
        return {
            "error": "MCP client not configured",
        }

    mcp_client = context.mcp_client

    try:
        # Get pending action
        actions = state.get("actions", [])
        observations = state.get("observations", [])

        logger.debug(f"[EXECUTE NODE] Actions: {len(actions)}, Observations: {len(observations)}")

        if len(actions) <= len(observations):
            # No pending action
            logger.debug("[EXECUTE NODE] No pending action to execute")
            return {}

        # Get the latest action
        action = actions[-1]
        tool_name = action.get("tool_name", "")
        tool_input = action.get("tool_input", {})

        logger.debug(f"[EXECUTE NODE] Executing tool: {tool_name}")
        logger.debug(f"  - tool_input: {tool_input}")

        # Execute tool
        start_time = time.time()
        try:
            if tool_name == "kb_search":
                # KB search with subject and kb_id
                query = tool_input.get("query", "")
                # Use qdrant_subject from config for proper collection matching
                from agent_htlt.config import get_config
                config = get_config()
                subject = config.qdrant_subject  # "htlt" for Qdrant collections
                grade = state.get("grade", 12)  # Default grade 12
                top_k = tool_input.get("top_k", 5)

                logger.debug("[EXECUTE NODE] KB search params:")
                logger.debug(f"  - query: '{query[:100] if query else 'None'}...'")
                logger.debug(f"  - subject: {subject}")
                logger.debug(f"  - kb_id (grade): {grade}")
                logger.debug(f"  - top_k: {top_k}")

                tool_result = await mcp_client.call_tool("kb_search", {
                    "query": query,
                    "subject": subject,
                    "kb_id": grade,
                    "top_k": top_k,
                })

                logger.debug(f"[EXECUTE NODE] Raw tool_result type: {type(tool_result)}")
                logger.debug(f"[EXECUTE NODE] Raw tool_result: {str(tool_result)[:500]}...")

                # Extract content from ToolResult and parse JSON/Python literal if needed
                if tool_result and hasattr(tool_result, 'content'):
                    content = tool_result.content
                    logger.debug(f"[EXECUTE NODE] Extracted content type: {type(content)}")
                    # Handle string content (JSON or Python literal)
                    if isinstance(content, str):
                        result = None
                        try:
                            result = json.loads(content)
                        except json.JSONDecodeError:
                            # Try Python literal (handles single quotes)
                            try:
                                result = ast.literal_eval(content)
                            except (ValueError, SyntaxError):
                                result = content
                    else:
                        result = content
                elif tool_result and isinstance(tool_result, dict):
                    result = tool_result.get('content')
                else:
                    result = tool_result

                logger.debug(f"[EXECUTE NODE] Parsed result type: {type(result)}")
                if isinstance(result, list):
                    logger.debug(f"[EXECUTE NODE] Result: {len(result)} items")
                    for i, item in enumerate(result[:3]):
                        logger.debug(f"  - Item {i}: {str(item)[:200]}...")
                elif isinstance(result, str):
                    logger.debug(f"[EXECUTE NODE] Result: {len(result)} chars")
                    logger.debug(f"  - Preview: {result[:300]}...")
                else:
                    logger.debug(f"[EXECUTE NODE] Result: {str(result)[:300]}...")

                # ============================================
                # Phase 2: Cache KB results in semantic memory
                # ============================================
                if context and result:
                    try:
                        cache_results = result if isinstance(result, list) else [result]
                        await context.cache_kb_results(query, cache_results)
                        logger.debug(f"Cached {len(cache_results)} KB results")
                    except Exception as cache_error:
                        logger.warning(f"Failed to cache KB results: {cache_error}")
            else:
                # Unknown tool
                result = None
                logger.debug(f"[EXECUTE NODE] Unknown tool: {tool_name}")

            execute_time_ms = (time.time() - start_time) * 1000

            # Track latency
            updates: Dict[str, Any] = {
                "latency_execute_ms": state.get("latency_execute_ms", 0.0) + execute_time_ms,
            }

            # Track kb_search latency separately
            if tool_name == "kb_search":
                updates["latency_kb_search_ms"] = state.get("latency_kb_search_ms", 0.0) + execute_time_ms

            return updates

        except Exception as e:
            logger.debug(f"[EXECUTE NODE] Tool execution error: {e}")
            execute_time_ms = (time.time() - start_time) * 1000
            # Error will be handled in observe node, just track latency
            return {
                "latency_execute_ms": state.get("latency_execute_ms", 0.0) + execute_time_ms,
            }

    except Exception as e:
        logger.debug(f"[EXECUTE NODE] ERROR: {e}")
        return {
            "error": str(e),
        }
