"""Common ReAct prompts shared across agents.

Provides standardized ReAct format prompts and scratchpad builders.
"""

from typing import Any, Dict, List

# =============================================================================
# REACT FORMAT PROMPTS
# =============================================================================

REACT_FORMAT_PROMPT = """## Reasoning Format

Use the following format for reasoning and actions:

Thought: <your reasoning about what to do>
Action: <tool name to use>
Action Input: <input for the tool>

OR if you have enough information to answer:

Thought: <your reasoning>
Final Answer: <your complete answer to the question>

## Guidelines:
- Always start with a Thought
- Use kb_search to find relevant information from the knowledge base
- Only give Final Answer when you have sufficient information
- If blocked by a guardrail, respect the suggestion and try a different approach
- Keep answers educational and appropriate for the student's grade level"""


REACT_FORMAT_PROMPT_VI = """## Định dạng Lý luận

Sử dụng định dạng sau để suy luận và hành động:

Thought: <lý do và suy nghĩ của bạn>
Action: <tên công cụ sử dụng>
Action Input: <đầu vào cho công cụ>

HOẶC nếu bạn đã có đủ thông tin để trả lời:

Thought: <lý do của bạn>
Final Answer: <câu trả lời đầy đủ cho câu hỏi>

## Hướng dẫn:
- Luôn bắt đầu với Thought
- Sử dụng kb_search để tìm thông tin liên quan từ cơ sở kiến thức
- Chỉ đưa ra Final Answer khi bạn có đủ thông tin
- Nếu bị chặn bởi guardrail, tôn trọng gợi ý và thử cách tiếp cận khác
- Giữ câu trả lời mang tính giáo dục và phù hợp với cấp độ lớp của học sinh"""


# =============================================================================
# SCRATCHPAD BUILDERS
# =============================================================================

def build_scratchpad(
    thoughts: List[str],
    actions: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
    max_observation_length: int = 1000,
) -> str:
    """Build scratchpad from ReAct history.

    Args:
        thoughts: List of thoughts
        actions: List of action dicts with tool_name and tool_input
        observations: List of observation dicts with result, error, blocked_by
        max_observation_length: Max chars per observation

    Returns:
        Formatted scratchpad string
    """
    if not thoughts and not actions and not observations:
        return ""

    parts = []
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
            obs_str = _format_observation(obs, max_observation_length)
            parts.append(f"Observation: {obs_str}")

    return "\n".join(parts)


def _format_observation(obs: Dict[str, Any], max_length: int = 1000) -> str:
    """Format a single observation.

    Args:
        obs: Observation dict
        max_length: Max chars to include

    Returns:
        Formatted observation string
    """
    if obs.get("blocked_by"):
        obs_str = f"[BLOCKED by {obs['blocked_by']}] {obs.get('error', '')}"
        if obs.get("suggestion"):
            obs_str += f"\nSuggestion: {obs['suggestion']}"
        return obs_str

    if obs.get("error"):
        return f"[ERROR] {obs['error']}"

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
        return "\n---\n".join(result_parts)[:max_length]

    if isinstance(result, dict):
        return str(result)[:max_length]

    return str(result)[:max_length]


def build_full_react_prompt(
    system_prompt: str,
    scratchpad: str,
    query: str,
    tool_descriptions: str = "",
    react_format: str = REACT_FORMAT_PROMPT,
) -> str:
    """Build full ReAct prompt for LLM.

    Args:
        system_prompt: System/subject prompt
        scratchpad: ReAct history scratchpad
        query: User query
        tool_descriptions: Available tool descriptions
        react_format: ReAct format prompt to use

    Returns:
        Complete prompt string
    """
    parts = [system_prompt]

    if tool_descriptions:
        parts.append(f"\n## Available Tools:\n{tool_descriptions}")

    parts.append(f"\n{react_format}")

    if scratchpad:
        parts.append(f"\n## Previous reasoning:\n{scratchpad}")

    parts.append(f"\n## Question: {query}")
    parts.append("\nThought:")

    return "\n".join(parts)


# =============================================================================
# TOOL DESCRIPTIONS
# =============================================================================

DEFAULT_TOOL_DESCRIPTIONS = """
- kb_search: Tìm kiếm trong cơ sở tri thức
  Input: {"query": "câu hỏi hoặc từ khóa tìm kiếm"}
  Output: Danh sách kết quả liên quan từ sách

- qa_bank_search: Tìm kiếm trong ngân hàng câu hỏi
  Input: {"query": "câu hỏi cần tìm"}
  Output: Câu hỏi và đáp án tương tự nếu có
"""


def format_tool_descriptions(tools: List[Dict[str, Any]]) -> str:
    """Format tool descriptions for prompt.

    Args:
        tools: List of tool dicts with name, description, input_schema

    Returns:
        Formatted tool descriptions string
    """
    if not tools:
        return DEFAULT_TOOL_DESCRIPTIONS

    lines = []
    for tool in tools:
        name = tool.get("name", "unknown")
        desc = tool.get("description", "No description")
        lines.append(f"- {name}: {desc}")

        # Add input schema if available
        schema = tool.get("input_schema", tool.get("inputSchema", {}))
        if schema:
            props = schema.get("properties", {})
            if props:
                lines.append(f"  Input: {list(props.keys())}")

    return "\n".join(lines)
