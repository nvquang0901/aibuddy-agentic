"""Observe node for HTLT agent (KB-only mode)."""

import ast
import json
import time
from typing import Any, Dict, Optional

from agent_htlt.agent.state import HTLTLoopState
from agent_htlt.agent.context import AgentContext
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.nodes.observe")


async def observe_node(state: HTLTLoopState) -> Dict[str, Any]:
    """Observe node: Record observation from tool execution (KB-only mode).

    Args:
        state: Current agent state

    Returns:
        State updates with observation
    """
    try:
        # Get latest action
        actions = state.get("actions", [])
        observations = state.get("observations", [])

        if len(actions) <= len(observations):
            # No new action to observe
            logger.warning("Observe called with no new action")
            return {}

        # Get the latest action
        action = actions[-1]
        tool_name = action.get("tool_name", "")
        tool_input = action.get("tool_input", {})

        # Get MCP client from context
        context: Optional[AgentContext] = state.get("context")
        mcp_client = context.mcp_client if context else None

        # Execute tool and create observation
        start_time = time.time()
        try:
            if tool_name == "kb_search":
                # KB search with subject and kb_id
                if mcp_client is None:
                    raise RuntimeError("MCP client not configured in context")

                query = tool_input.get("query", "")
                # Use qdrant_subject from config for proper collection matching
                from agent_htlt.config import get_config
                config = get_config()
                subject = config.qdrant_subject  # "htlt" for Qdrant collections
                grade = state.get("grade", 12)  # Default grade 12
                top_k = tool_input.get("top_k", 5)

                logger.info(f"KB search: query='{query[:50]}...', subject={subject}, kb_id={grade}")
                tool_result = await mcp_client.call_tool("kb_search", {
                    "query": query,
                    "subject": subject,
                    "kb_id": grade,
                    "top_k": top_k,
                })

                # Extract content from ToolResult and parse JSON/Python literal if needed
                if tool_result and hasattr(tool_result, 'content'):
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
                    else:
                        result = content
                elif tool_result and isinstance(tool_result, dict):
                    result = tool_result.get('content')
                else:
                    result = tool_result

                logger.info(f"KB search result type: {type(result)}, has content: {bool(result)}")
            else:
                # Unknown tool
                result = None
                logger.warning(f"Unknown tool: {tool_name}")

            execution_time = (time.time() - start_time) * 1000

            # Create observation
            observation = {
                "tool_name": tool_name,
                "result": result,
                "error": None,
                "execution_time_ms": execution_time,
            }

        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            execution_time = (time.time() - start_time) * 1000

            observation = {
                "tool_name": tool_name,
                "result": None,
                "error": str(e),
                "execution_time_ms": execution_time,
            }

        # Add observation to list
        new_observations = list(observations)
        new_observations.append(observation)

        # Update KB context if we got results
        kb_context = state.get("kb_context", "")
        if observation.get("result") and tool_name == "kb_search":
            # Format KB results
            kb_results = observation["result"]
            if isinstance(kb_results, list):
                context_parts = []
                for result in kb_results[:5]:  # Top 5
                    if isinstance(result, dict):
                        content = result.get("content", "")
                        if content:
                            context_parts.append(content)
                if context_parts:
                    kb_context = "\n\n".join(context_parts)

        # Track latency
        observe_time_ms = (time.time() - start_time) * 1000

        # Increment iteration after observe (for KB-only mode, this happens once)
        current_iteration = state.get("current_iteration", 0) + 1

        return {
            "observations": new_observations,
            "kb_context": kb_context,
            "current_iteration": current_iteration,
            "latency_observe_ms": state.get("latency_observe_ms", 0.0) + observe_time_ms,
        }

    except Exception as e:
        logger.error(f"Observe node error: {e}")
        observe_time_ms = (time.time() - start_time) * 1000
        return {
            "error": str(e),
            "latency_observe_ms": state.get("latency_observe_ms", 0.0) + observe_time_ms,
        }
