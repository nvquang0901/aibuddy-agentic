"""Execute node for Block agent ReAct loop.

Uses shared base_execute_node from agent-commons with Block-specific configuration.
"""

from typing import Any, Dict

# Import shared execute node from agent-commons
from agent_commons.react.nodes import base_execute_node

from agent_block.agent.state import BlockLoopState


async def execute_node(state: BlockLoopState) -> Dict[str, Any]:
    """Execute node: Execute the decided action.

    Wraps base_execute_node with Block-specific subject configuration.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with observation
    """
    # Call shared execute node with Block-specific subject
    return await base_execute_node(
        state=dict(state),
        subject="block",
        kb_id_field="grade",
    )
