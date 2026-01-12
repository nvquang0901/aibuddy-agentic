"""Observe node - Process tool results."""

from typing import Dict, Any

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.state import AgentLoopState

logger = AgentLogger("agent_tutor.nodes.observe")


async def observe_node(state: AgentLoopState) -> Dict[str, Any]:
    """Process observation and prepare for next iteration.

    Args:
        state: Current agent state

    Returns:
        State updates with incremented iteration
    """
    current_iteration = state.get("current_iteration", 0)
    max_iterations = state.get("max_iterations", 10)

    # Increment iteration
    new_iteration = current_iteration + 1

    # Log observation
    observations = state.get("observations", [])
    if observations:
        last_obs = observations[-1]
        if isinstance(last_obs, dict):
            tool_name = last_obs.get("tool_name", "unknown")
            if last_obs.get("error"):
                logger.warning(
                    f"Iteration {new_iteration}: {tool_name} failed - {last_obs['error']}"
                )
            else:
                logger.info(
                    f"Iteration {new_iteration}: {tool_name} completed"
                )

    # Check if should continue
    is_complete = new_iteration >= max_iterations

    if is_complete:
        logger.warning(f"Max iterations ({max_iterations}) reached")

    return {
        "current_iteration": new_iteration,
        "is_complete": is_complete,
    }
