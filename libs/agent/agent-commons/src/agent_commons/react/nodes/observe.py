"""Base observe node for ReAct agent loops.

Provides shared observe logic that can be used by all ReAct agents.
"""

import logging
import time
from typing import Any, Dict

logger = logging.getLogger(__name__)


async def base_observe_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Base observe node: Process observation and prepare for next iteration.

    This node increments the iteration counter and logs observation status.
    It's generally the same across all ReAct agents.

    Args:
        state: Current agent state

    Returns:
        State updates with incremented iteration
    """
    start_time = time.time()

    # Increment iteration counter
    current = state.get("current_iteration", 0)
    max_iter = state.get("max_iterations", 10)

    updates: Dict[str, Any] = {
        "current_iteration": current + 1,
    }

    # Log observation
    observations = state.get("observations", [])
    if observations:
        last_obs = observations[-1]
        tool_name = last_obs.get("tool_name", "unknown")

        if last_obs.get("error"):
            logger.warning(f"Observation error for {tool_name}: {last_obs['error']}")
        elif last_obs.get("blocked_by"):
            logger.info(f"Action {tool_name} blocked by {last_obs['blocked_by']}")
        else:
            logger.debug(f"Observation for {tool_name}: success")

    # Check if max iterations reached
    if current + 1 >= max_iter:
        logger.warning(f"Approaching max iterations: {current + 1}/{max_iter}")

    # Track latency
    observe_time_ms = (time.time() - start_time) * 1000
    updates["latency_observe_ms"] = state.get("latency_observe_ms", 0.0) + observe_time_ms

    return updates
