"""
ReAct pattern utilities for AI Buddy subject agents.

Provides shared functions for parsing ReAct format outputs and building
scratchpads. This eliminates duplicate parse_react_output() implementations
across agents.
"""

import re
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


def parse_react_output(response: str) -> Dict[str, Any]:
    """Parse ReAct format output from LLM.

    Extracts thought, action, action_input, and final_answer from
    the LLM response in ReAct format.

    Expected formats:

    Format 1 (Tool call):
        Thought: <reasoning about the task>
        Action: <tool_name>
        Action Input: <input for the tool>

    Format 2 (Final answer):
        Thought: <reasoning about the task>
        Final Answer: <the final response>

    Args:
        response: Raw LLM response text

    Returns:
        Dict with keys:
            - thought: Extracted reasoning (str)
            - action: Tool name if action taken (str or None)
            - action_input: Tool input if action taken (str or None)
            - final_answer: Final answer if complete (str or None)

    Example:
        >>> result = parse_react_output('''
        ... Thought: I need to search the knowledge base
        ... Action: kb_search
        ... Action Input: quantum mechanics basics
        ... ''')
        >>> result['action']
        'kb_search'
        >>> result['action_input']
        'quantum mechanics basics'
    """
    result: Dict[str, Any] = {
        "thought": "",
        "action": None,
        "action_input": None,
        "final_answer": None,
    }

    if not response:
        return result

    # Extract thought - everything between "Thought:" and next section
    thought_match = re.search(
        r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)",
        response,
        re.DOTALL | re.IGNORECASE
    )
    if thought_match:
        result["thought"] = thought_match.group(1).strip()

    # Check for final answer first (takes precedence)
    final_match = re.search(
        r"Final Answer:\s*(.+?)$",
        response,
        re.DOTALL | re.IGNORECASE
    )
    if final_match:
        result["final_answer"] = final_match.group(1).strip()
        return result

    # Extract action (tool name)
    action_match = re.search(
        r"Action:\s*(\w+)",
        response,
        re.IGNORECASE
    )
    if action_match:
        result["action"] = action_match.group(1).strip()

    # Extract action input
    input_match = re.search(
        r"Action Input:\s*(.+?)(?=Thought:|Action:|Observation:|$)",
        response,
        re.DOTALL | re.IGNORECASE
    )
    if input_match:
        result["action_input"] = input_match.group(1).strip()

    return result


def build_scratchpad(
    thoughts: List[str],
    actions: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
    max_entries: int = 10,
) -> str:
    """Build ReAct scratchpad from history.

    Creates a formatted scratchpad showing the history of thoughts,
    actions, and observations for the LLM to continue reasoning.

    Args:
        thoughts: List of previous thoughts
        actions: List of previous actions (each with tool_name, tool_input)
        observations: List of previous observations (each with result)
        max_entries: Maximum number of entries to include (default: 10)

    Returns:
        Formatted scratchpad string

    Example:
        >>> scratchpad = build_scratchpad(
        ...     thoughts=["I need to search for information"],
        ...     actions=[{"tool_name": "kb_search", "tool_input": {"query": "test"}}],
        ...     observations=[{"result": "Found relevant content..."}]
        ... )
    """
    if not thoughts and not actions and not observations:
        return ""

    lines: List[str] = []

    # Determine the number of complete iterations
    num_iterations = min(
        len(thoughts),
        len(actions) if actions else len(thoughts),
        max_entries
    )

    for i in range(num_iterations):
        # Add thought
        if i < len(thoughts):
            lines.append(f"Thought: {thoughts[i]}")

        # Add action
        if i < len(actions):
            action = actions[i]
            tool_name = action.get("tool_name", "unknown")
            tool_input = action.get("tool_input", {})

            # Format tool input
            if isinstance(tool_input, dict):
                input_str = tool_input.get("query", str(tool_input))
            else:
                input_str = str(tool_input)

            lines.append(f"Action: {tool_name}")
            lines.append(f"Action Input: {input_str}")

        # Add observation
        if i < len(observations):
            obs = observations[i]
            result = obs.get("result", "")

            # Truncate long observations
            if len(result) > 500:
                result = result[:500] + "..."

            lines.append(f"Observation: {result}")

    return "\n".join(lines)


def format_tool_descriptions(tools: List[Dict[str, Any]]) -> str:
    """Format tool descriptions for inclusion in prompts.

    Args:
        tools: List of tool definitions with name, description

    Returns:
        Formatted tool descriptions string

    Example:
        >>> tools = [
        ...     {"name": "kb_search", "description": "Search knowledge base"},
        ...     {"name": "respond", "description": "Provide final answer"}
        ... ]
        >>> print(format_tool_descriptions(tools))
        - kb_search: Search knowledge base
        - respond: Provide final answer
    """
    lines = []
    for tool in tools:
        name = tool.get("name", "unknown")
        description = tool.get("description", "No description")
        lines.append(f"- {name}: {description}")
    return "\n".join(lines)


def should_use_direct_answer(
    kb_context: str,
    current_iteration: int,
    intent: str,
    min_context_length: int = 200,
    allowed_intents: Optional[List[str]] = None,
) -> bool:
    """Check if we should use direct answer mode (skip ReAct).

    Direct answer mode is used when:
    - We have sufficient KB context
    - This is the first iteration
    - Intent is suitable for direct answering

    Args:
        kb_context: Knowledge base context
        current_iteration: Current ReAct iteration number
        intent: Detected user intent
        min_context_length: Minimum KB context length for direct answer
        allowed_intents: List of intents that allow direct answer

    Returns:
        True if direct answer mode should be used
    """
    if allowed_intents is None:
        allowed_intents = ["question_answering", "theory", "explanation"]

    has_good_context = len(kb_context or "") >= min_context_length
    is_first_iteration = current_iteration == 0
    is_allowed_intent = intent in allowed_intents

    return has_good_context and is_first_iteration and is_allowed_intent


# ReAct format prompt template (can be customized per agent)
REACT_FORMAT_PROMPT = """
## ReAct Format

Use this format to think step-by-step:

Thought: <your reasoning about what to do next>
Action: <tool_name>
Action Input: <input for the tool>

Or when you have the final answer:

Thought: <your reasoning>
Final Answer: <your complete response to the user>

Important:
- Always include "Thought:" before deciding on an action
- Use "Final Answer:" when you have enough information to respond
- Be concise in your thoughts
"""
