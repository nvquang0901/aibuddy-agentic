"""Execute node for VHNT agent ReAct loop."""

import ast
import json
import time
from typing import Any, Dict, Optional

from agent_vhnt.agent.state import VHNTLoopState
from agent_vhnt.agent.context import AgentContext
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_vhnt.nodes.execute")


async def execute_node(state: VHNTLoopState) -> Dict[str, Any]:
    """Execute node: Execute the decided action.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with observation
    """
    actions = state.get("actions", [])
    observations = state.get("observations", [])

    if len(actions) <= len(observations):
        logger.warning("No pending action to execute")
        return {}

    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    mcp_client = context.mcp_client if context else None
    guardrail_chain = context.guardrail_chain if context else None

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
            raise RuntimeError("MCP client not configured in context")

        # Handle respond action
        if tool_name == "respond":
            # Respond is handled in respond node
            observation = {
                "tool_name": tool_name,
                "result": "Response will be generated",
                "error": None,
                "execution_time_ms": (time.time() - start_time) * 1000,
            }
        elif tool_name == "kb_search":
            # Execute KB search with subject and kb_id
            query = tool_input.get("query", state.get("normalized_query", ""))
            # Use qdrant_subject from config for proper collection matching
            from agent_vhnt.config import get_config
            config = get_config()
            subject = config.qdrant_subject  # "vhnt" for Qdrant collections
            grade = state.get("grade", 12)  # Default grade 12
            top_k = tool_input.get("top_k", 5)

            logger.info(f"KB search: query='{query[:50]}...', subject={subject}, kb_id={grade}")
            tool_result = await mcp_client.call_tool(
                tool_name="kb_search",
                arguments={
                    "query": query,
                    "subject": subject,
                    "kb_id": grade,
                    "top_k": top_k,
                },
            )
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

            observation = {
                "tool_name": tool_name,
                "result": result,
                "error": None,
                "execution_time_ms": (time.time() - start_time) * 1000,
            }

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

        # Update KB search remaining
        execute_time_ms = (time.time() - start_time) * 1000
        updates: Dict[str, Any] = {
            "observations": observations,
            "latency_execute_ms": state.get("latency_execute_ms", 0.0) + execute_time_ms,
        }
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
