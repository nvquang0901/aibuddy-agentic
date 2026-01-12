"""Reason node - LLM reasoning step."""

from typing import Dict, Any, Optional

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.state import AgentLoopState
from agent_tutor.agent.context import AgentContext
from agent_tutor.agent.prompts.react import REACT_SYSTEM_PROMPT, build_scratchpad
from agent_tutor.agent.parser import ReActOutputParser

logger = AgentLogger("agent_tutor.nodes.reason")

# Parser can be module-level as it's stateless
_parser = ReActOutputParser()


async def reason_node(state: AgentLoopState) -> Dict[str, Any]:
    """Execute reasoning step.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with thought and action
    """
    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")
    if context is None or context.llm_core is None:
        logger.error("LLM core not configured in context")
        return {
            "error": "LLM core not initialized",
            "is_complete": True,
        }

    llm_core = context.llm_core

    # Build scratchpad
    scratchpad = build_scratchpad(
        thoughts=state.get("thoughts", []),
        actions=state.get("actions", []),
        observations=state.get("observations", []),
    )

    # Build prompt
    prompt = REACT_SYSTEM_PROMPT.format(
        tool_descriptions=state.get("tool_descriptions", "No tools available"),
        scratchpad=scratchpad,
        query=state.get("normalized_query", ""),
    )

    try:
        # Call LLM
        from llm_core.models import Message
        response = await llm_core.generate([
            Message(role="user", content=prompt)
        ])

        # Parse response
        result = _parser.parse(response.content)

        logger.debug(f"Thought: {result.thought[:100]}...")
        logger.debug(f"Action: {result.action}")

        # Build updates
        updates = {
            "thoughts": state.get("thoughts", []) + [result.thought],
            "total_tokens": state.get("total_tokens", 0) + response.usage.total_tokens,
        }

        if result.is_final:
            updates["final_answer"] = result.action_input
            updates["is_complete"] = True
        else:
            updates["actions"] = state.get("actions", []) + [{
                "tool_name": result.action,
                "tool_input": result.action_input if isinstance(result.action_input, dict) else {"input": result.action_input},
                "raw_output": result.raw_output,
            }]

        return updates

    except Exception as e:
        logger.error(f"Reasoning error: {e}")
        return {
            "error": str(e),
            "is_complete": True,
        }
