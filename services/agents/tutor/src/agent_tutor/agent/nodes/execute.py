"""Execute node - Tool execution step."""

import time
from typing import Dict, Any, Optional

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.state import AgentLoopState
from agent_tutor.agent.context import AgentContext

logger = AgentLogger("agent_tutor.nodes.execute")


async def execute_node(state: AgentLoopState) -> Dict[str, Any]:
    """Execute tool call.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with observation
    """
    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    mcp_client = context.mcp_client if context else None

    actions = state.get("actions", [])
    if not actions:
        return {
            "observations": state.get("observations", []) + [{
                "tool_name": "unknown",
                "result": None,
                "error": "No action to execute",
                "execution_time_ms": 0,
            }]
        }

    # Get latest action
    action = actions[-1]
    tool_name = action.get("tool_name", "")
    tool_input = action.get("tool_input", {})

    # Handle respond action (should not reach here, but safety check)
    if tool_name.lower() == "respond":
        return {
            "final_answer": tool_input.get("input", str(tool_input)),
            "is_complete": True,
        }

    start_time = time.time()

    try:
        if not mcp_client:
            raise RuntimeError("MCP client not configured in context")

        # Call tool
        result = await mcp_client.call_tool(tool_name, tool_input)

        execution_time = (time.time() - start_time) * 1000

        if result.success:
            logger.info(f"Tool executed: {tool_name} ({execution_time:.2f}ms)")
            return {
                "observations": state.get("observations", []) + [{
                    "tool_name": tool_name,
                    "result": result.content,
                    "error": None,
                    "execution_time_ms": execution_time,
                }]
            }
        else:
            error_msg = result.error.message if result.error else "Unknown error"
            logger.warning(f"Tool error: {tool_name}: {error_msg}")
            return {
                "observations": state.get("observations", []) + [{
                    "tool_name": tool_name,
                    "result": None,
                    "error": error_msg,
                    "execution_time_ms": execution_time,
                }]
            }

    except Exception as e:
        execution_time = (time.time() - start_time) * 1000
        logger.error(f"Tool execution error: {tool_name}: {e}")
        return {
            "observations": state.get("observations", []) + [{
                "tool_name": tool_name,
                "result": None,
                "error": str(e),
                "execution_time_ms": execution_time,
            }]
        }
