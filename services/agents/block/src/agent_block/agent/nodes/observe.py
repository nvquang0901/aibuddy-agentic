"""Observe node for Block agent ReAct loop.

Uses shared base_observe_node from agent-commons.
"""

from typing import Any, Dict

# Import shared observe node from agent-commons
from agent_commons.react.nodes import base_observe_node

from agent_block.agent.state import BlockLoopState


async def observe_node(state: BlockLoopState) -> Dict[str, Any]:
    """Observe node: Process observation and prepare for next iteration.

    Uses shared base_observe_node from agent-commons.

    Args:
        state: Current agent state

    Returns:
        State updates with incremented iteration
    """
    return await base_observe_node(dict(state))
