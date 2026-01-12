"""ReAct format prompts for HTLT agent.

Note: HTLT uses KB-only mode, so ReAct format is simplified.
"""

# Simplified ReAct format for KB-only mode
REACT_FORMAT_PROMPT = """You are an educational AI assistant specializing in History and Geography.

In KB-only mode, you work as follows:
1. Analyze the knowledge base context provided
2. Compose a clear, educational answer
3. Use timeline formatting when appropriate
4. Focus on accuracy and educational value

Format your response clearly and concisely."""


def build_scratchpad(
    thoughts: list,
    actions: list,
    observations: list,
) -> str:
    """Build scratchpad from previous interactions (simplified for KB-only).

    Args:
        thoughts: List of thoughts
        actions: List of actions
        observations: List of observations

    Returns:
        Formatted scratchpad string
    """
    if not thoughts and not actions:
        return ""

    parts = []

    # Add thoughts
    for i, thought in enumerate(thoughts):
        parts.append(f"Thought {i+1}: {thought}")

    # Add actions and observations
    for i, (action, obs) in enumerate(zip(actions, observations)):
        tool_name = action.get("tool_name", "unknown")
        parts.append(f"\nAction {i+1}: {tool_name}")

        if obs.get("error"):
            parts.append(f"Observation {i+1}: Error - {obs['error']}")
        elif obs.get("result"):
            result_summary = str(obs["result"])[:200]  # Truncate
            parts.append(f"Observation {i+1}: {result_summary}")

    return "\n".join(parts)
