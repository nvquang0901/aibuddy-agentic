"""ReAct prompts for VHNT agent."""

from typing import List, Dict, Any

REACT_FORMAT_PROMPT = """Use the following format for reasoning and actions:

Thought: <your reasoning about what to do>
Action: <tool name to use>
Action Input: <input for the tool>

OR if you have enough information to answer:

Thought: <your reasoning>
Final Answer: <your complete answer to the question>

Important guidelines:
- Always start with a Thought
- Use kb_search to find relevant information from the knowledge base
- Only give Final Answer when you have sufficient information
- If blocked by a guardrail, respect the suggestion and try a different approach
- Keep answers educational and appropriate for the student's grade level
- When presenting poetry, preserve verse structure and line breaks
- When citing literary works, include author and work title"""


def build_scratchpad(
    thoughts: List[str],
    actions: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
) -> str:
    """Build scratchpad from ReAct history.

    Args:
        thoughts: List of thoughts
        actions: List of action dicts
        observations: List of observation dicts

    Returns:
        Formatted scratchpad string
    """
    if not thoughts and not actions and not observations:
        return ""

    parts = []

    # Interleave thoughts, actions, and observations
    max_len = max(len(thoughts), len(actions), len(observations))

    for i in range(max_len):
        if i < len(thoughts):
            parts.append(f"Thought: {thoughts[i]}")

        if i < len(actions):
            action = actions[i]
            tool_name = action.get("tool_name", "unknown")
            tool_input = action.get("tool_input", {})
            input_str = tool_input.get("query", str(tool_input))
            parts.append(f"Action: {tool_name}")
            parts.append(f"Action Input: {input_str}")

        if i < len(observations):
            obs = observations[i]
            if obs.get("blocked_by"):
                obs_str = f"[BLOCKED by {obs['blocked_by']}] {obs.get('error', '')}"
                if obs.get("suggestion"):
                    obs_str += f"\nSuggestion: {obs['suggestion']}"
            elif obs.get("error"):
                obs_str = f"[ERROR] {obs['error']}"
            else:
                result = obs.get("result", "")
                if isinstance(result, list):
                    # Format KB results
                    result_parts = []
                    for r in result[:3]:
                        if isinstance(r, dict):
                            content = r.get("content", str(r))[:500]
                            result_parts.append(content)
                        else:
                            result_parts.append(str(r)[:500])
                    obs_str = "\n---\n".join(result_parts)
                elif isinstance(result, dict):
                    obs_str = str(result)[:1000]
                else:
                    obs_str = str(result)[:1000]
            parts.append(f"Observation: {obs_str}")

    return "\n".join(parts)


def build_full_prompt(
    system_prompt: str,
    scratchpad: str,
    query: str,
    tool_descriptions: str = "",
) -> str:
    """Build full prompt for LLM.

    Args:
        system_prompt: System/subject prompt
        scratchpad: ReAct history scratchpad
        query: User query
        tool_descriptions: Available tool descriptions

    Returns:
        Complete prompt string
    """
    parts = [system_prompt]

    if tool_descriptions:
        parts.append(f"\nAvailable Tools:\n{tool_descriptions}")

    parts.append(REACT_FORMAT_PROMPT)

    if scratchpad:
        parts.append(f"\nPrevious reasoning:\n{scratchpad}")

    parts.append(f"\nQuestion: {query}")
    parts.append("\nThought:")

    return "\n".join(parts)
