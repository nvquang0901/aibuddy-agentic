"""Base execute node for ReAct agent loops.

Provides shared execute logic that can be used by all ReAct agents.
"""

import ast
import json
import logging
import time
from typing import Any, Dict, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class AgentContextProtocol(Protocol):
    """Protocol for agent context used in execute node."""

    mcp_client: Any
    guardrail_chain: Optional[Any]

    async def cache_kb_results(self, query: str, results: list) -> None:
        """Cache KB results in semantic memory."""
        ...


async def base_execute_node(
    state: Dict[str, Any],
    subject: str = "general",
    kb_id_field: str = "grade",
) -> Dict[str, Any]:
    """Base execute node: Execute the decided action.

    This provides the core execute logic shared across all ReAct agents.
    Agent-specific execute nodes can call this and add custom behavior.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)
        subject: Subject code for KB search (e.g., 'block', 'ttnt')
        kb_id_field: Field name in state containing KB ID (default: 'grade')

    Returns:
        State updates with observation
    """
    # Get dependencies from context
    context = state.get("context")
    if context is None:
        logger.error("Context not configured")
        return {}

    mcp_client = getattr(context, "mcp_client", None)
    guardrail_chain = getattr(context, "guardrail_chain", None)

    actions = state.get("actions", [])
    observations = state.get("observations", [])

    if len(actions) <= len(observations):
        logger.warning("No pending action to execute")
        return {}

    # Get the last action
    action = actions[-1]
    tool_name = action.get("tool_name", "")
    tool_input = action.get("tool_input", {})

    start_time = time.time()

    # Check guardrails
    if guardrail_chain is not None:
        guardrail_result = await guardrail_chain.check(
            state=dict(state),
            action=action,
        )

        if not guardrail_result.allowed:
            logger.info(f"Action blocked by guardrail: {guardrail_result.guardrail_name}")
            execute_time_ms = (time.time() - start_time) * 1000
            observation = {
                "tool_name": tool_name,
                "result": None,
                "error": guardrail_result.message,
                "blocked_by": guardrail_result.guardrail_name,
                "suggestion": guardrail_result.alternative,
                "execution_time_ms": execute_time_ms,
            }
            observations = list(observations)
            observations.append(observation)
            return {
                "observations": observations,
                "latency_execute_ms": state.get("latency_execute_ms", 0.0) + execute_time_ms,
            }

    # Execute tool
    try:
        if mcp_client is None:
            raise RuntimeError("MCP client not configured")

        # Handle respond action - skip execution, handled in respond node
        if tool_name == "respond":
            observation = {
                "tool_name": tool_name,
                "result": "Response will be generated",
                "error": None,
                "execution_time_ms": (time.time() - start_time) * 1000,
            }
        elif tool_name == "kb_search":
            # Execute KB search with subject and kb_id
            query = tool_input.get("query", state.get("normalized_query", ""))
            kb_id = state.get(kb_id_field, 12)  # Default grade 12
            top_k = tool_input.get("top_k", 5)

            logger.info(f"KB search: query='{query[:50]}...', subject={subject}, kb_id={kb_id}")
            tool_result = await mcp_client.call_tool(
                tool_name="kb_search",
                arguments={
                    "query": query,
                    "subject": subject,
                    "kb_id": kb_id,
                    "top_k": top_k,
                },
            )

            # Parse result
            result = _parse_tool_result(tool_result)

            observation = {
                "tool_name": tool_name,
                "result": result,
                "error": None,
                "execution_time_ms": (time.time() - start_time) * 1000,
            }

            # Cache KB results in semantic memory
            if context and result and hasattr(context, "cache_kb_results"):
                try:
                    cache_results = result if isinstance(result, list) else [result]
                    await context.cache_kb_results(query, cache_results)
                    logger.debug(f"Cached {len(cache_results)} KB results")
                except Exception as cache_error:
                    logger.warning(f"Failed to cache KB results: {cache_error}")
        else:
            # Generic tool call
            result = await mcp_client.call_tool(
                tool_name=tool_name,
                arguments=tool_input,
            )
            observation = {
                "tool_name": tool_name,
                "result": result,
                "error": None,
                "execution_time_ms": (time.time() - start_time) * 1000,
            }

        observations = list(observations)
        observations.append(observation)

        # Build updates
        execute_time_ms = (time.time() - start_time) * 1000
        updates: Dict[str, Any] = {
            "observations": observations,
            "latency_execute_ms": state.get("latency_execute_ms", 0.0) + execute_time_ms,
        }

        # Update KB search remaining for kb_search
        if tool_name == "kb_search":
            kb_remaining = state.get("kb_search_remaining", 0)
            updates["kb_search_remaining"] = max(0, kb_remaining - 1)
            updates["latency_kb_search_ms"] = state.get("latency_kb_search_ms", 0.0) + execute_time_ms

        return updates

    except Exception as e:
        logger.error(f"Execute node error: {e}")
        execute_time_ms = (time.time() - start_time) * 1000
        observation = {
            "tool_name": tool_name,
            "result": None,
            "error": str(e),
            "execution_time_ms": execute_time_ms,
        }
        observations = list(observations)
        observations.append(observation)
        return {
            "observations": observations,
            "latency_execute_ms": state.get("latency_execute_ms", 0.0) + execute_time_ms,
        }


def _parse_tool_result(tool_result: Any) -> Any:
    """Parse tool result, handling various formats.

    Args:
        tool_result: Raw tool result from MCP client

    Returns:
        Parsed result
    """
    if tool_result and hasattr(tool_result, "content"):
        content = tool_result.content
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
            return result
        return content
    elif tool_result and isinstance(tool_result, dict):
        return tool_result.get("content", tool_result)
    return tool_result
