"""Base respond node for ReAct agent loops.

Provides shared respond logic with hooks for agent-specific formatting.
"""

import logging
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Type alias for formatting functions
FormatterFunc = Callable[[str], str]


async def base_respond_node(
    state: Dict[str, Any],
    formatters: Optional[List[FormatterFunc]] = None,
    fallback_message: str = "Xin lỗi, tôi không thể tìm được câu trả lời cho câu hỏi của bạn.",
) -> Dict[str, Any]:
    """Base respond node: Generate final response with formatting.

    This node finalizes the response, applies formatters, and handles hints.
    Agent-specific respond nodes can pass custom formatters.

    Args:
        state: Current agent state (must contain 'context' with AgentContext)
        formatters: Optional list of formatting functions to apply to answer
        fallback_message: Message to use when no answer is generated

    Returns:
        State updates with formatted final_answer
    """
    start_time = time.time()

    # Get final answer
    answer = state.get("final_answer", "")

    # If no answer yet, generate fallback
    if not answer:
        answer = _generate_fallback(state, fallback_message)

    # Apply formatters
    if formatters:
        for formatter in formatters:
            try:
                answer = formatter(answer)
            except Exception as e:
                logger.warning(f"Formatter failed: {e}")

    # Update hints if this was a hint request
    hints_given = state.get("hints_given", 0)
    metadata = state.get("metadata", {})

    if metadata.get("is_hint_request") and answer:
        hints_given += 1

    # Track latency
    respond_time_ms = (time.time() - start_time) * 1000

    return {
        "final_answer": answer,
        "is_complete": True,
        "hints_given": hints_given,
        "latency_respond_ms": state.get("latency_respond_ms", 0.0) + respond_time_ms,
    }


def _generate_fallback(state: Dict[str, Any], default_message: str) -> str:
    """Generate fallback response when no final answer.

    Args:
        state: Current agent state
        default_message: Default message if no fallback can be generated

    Returns:
        Fallback response string
    """
    # Check if we have observations to summarize
    observations = state.get("observations", [])
    thoughts = state.get("thoughts", [])

    # First, check for kb_results directly in state (from auto-prefetch)
    kb_results = state.get("kb_results", [])

    # Also check observations for kb_search results
    if observations:
        for obs in observations:
            if obs.get("tool_name") == "kb_search" and obs.get("result"):
                result = obs["result"]
                if isinstance(result, list):
                    kb_results.extend(result)
                elif isinstance(result, dict):
                    kb_results.append(result)

    if kb_results:
        # Format KB results as answer
        answer_parts = []
        for result in kb_results[:3]:
            if isinstance(result, dict):
                content = result.get("content", result.get("text", ""))
                if content:
                    answer_parts.append(content)
            elif isinstance(result, str) and result:
                answer_parts.append(result)

        if answer_parts:
            return "\n\n".join(answer_parts)

    # Check kb_context directly in state as last resort
    kb_context = state.get("kb_context", "")
    if kb_context and len(kb_context) > 50:  # Has meaningful content
        return kb_context

    # NOTE: Do NOT use thoughts as fallback - they are internal reasoning
    # and should never be shown to users (e.g., "Analyzing query about general")

    # Check for errors
    error = state.get("error")
    if error:
        return f"Xin lỗi, tôi gặp lỗi khi xử lý câu hỏi của bạn: {error}"

    # Default fallback
    return default_message
