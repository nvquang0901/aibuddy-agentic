"""Respond node for Block agent ReAct loop.

Uses shared base_respond_node from agent-commons with Block-specific formatters.
Includes streaming support for true end-to-end token streaming.
"""

from typing import Any, AsyncGenerator, Dict, List, Callable, Optional

# Import shared respond node from agent-commons
from agent_commons.react.nodes import base_respond_node
from agent_commons.http.middleware import AgentLogger

from agent_block.agent.state import BlockLoopState
from agent_block.agent.context import AgentContext
from agent_block.formatting.blocks import format_block_code
from agent_block.formatting.steps import format_step_by_step

logger = AgentLogger("agent_block.nodes.respond")

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20

# Block-specific fallback message
BLOCK_FALLBACK_MESSAGE = (
    "Xin lỗi, tôi không thể tìm được câu trả lời cho câu hỏi của bạn. "
    "Bạn có thể diễn đạt lại hoặc hỏi câu hỏi cụ thể hơn không?"
)

# System prompt for Block agent
BLOCK_KB_SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập thân thiện cho học sinh về Lập trình Khối (Block Coding).

## Thông tin tham khảo:
{kb_context}

## Hướng dẫn:
- Trả lời câu hỏi dựa trên thông tin tham khảo
- Giải thích từng bước một cho học sinh
- Sử dụng ví dụ trực quan về Scratch, Blockly, MakeCode
- Trả lời bằng tiếng Việt"""


def _get_block_formatters(context: Optional[AgentContext]) -> List[Callable[[str], str]]:
    """Get Block-specific formatters based on config.

    Args:
        context: Agent context with config

    Returns:
        List of formatter functions to apply
    """
    formatters: List[Callable[[str], str]] = []
    config = context.config if context else None

    # Apply block code formatting if enabled
    if config is None or config.block_formatting_enabled:
        formatters.append(format_block_code)

    # Apply step-by-step formatting if enabled
    if config is None or config.step_formatting_enabled:
        formatters.append(format_step_by_step)

    return formatters


async def respond_node(state: BlockLoopState) -> Dict[str, Any]:
    """Respond node: Generate final response with Block-specific formatting.

    Uses shared base_respond_node from agent-commons with Block formatters.

    Args:
        state: Current agent state

    Returns:
        State updates with formatted final_answer
    """
    # Get Block-specific formatters
    context: Optional[AgentContext] = state.get("context")
    formatters = _get_block_formatters(context)

    # Use shared respond node with Block formatters
    return await base_respond_node(
        state=dict(state),
        formatters=formatters,
        fallback_message=BLOCK_FALLBACK_MESSAGE,
    )


async def _generate_kb_response_stream(
    query: str,
    kb_context: str,
    context: AgentContext,
    conversation_history: List[Dict[str, str]],
) -> AsyncGenerator[str, None]:
    """Stream KB response tokens from LLM."""
    if not context or not context.llm_core:
        return

    try:
        from llm_core import Message

        system_prompt = BLOCK_KB_SYSTEM_PROMPT.format(
            kb_context=kb_context or "Không có ngữ cảnh từ KB."
        )

        messages: List[Message] = []
        messages.append(Message(role="system", content=system_prompt))

        for hist_msg in conversation_history[-MAX_HISTORY_MESSAGES:]:
            role = hist_msg.get("role", "user")
            content = hist_msg.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append(Message(role=role, content=content))

        messages.append(Message(role="user", content=query))

        async for token in context.llm_core.stream_chat(messages=messages, max_tokens=1024):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM streaming failed: {e}")
        return


async def respond_node_stream(state: BlockLoopState) -> AsyncGenerator[str, None]:
    """Streaming respond node: Stream final response tokens.

    Unlike respond_node which returns full response, this yields tokens
    as they're generated from LLM for true end-to-end streaming.

    Args:
        state: Current agent state

    Yields:
        Response tokens as strings
    """
    context: Optional[AgentContext] = state.get("context")
    query = state.get("normalized_query") or state.get("query", "")
    kb_context = state.get("kb_context", "")

    logger.info("[RESPOND NODE STREAM] Starting streaming response")

    # Get conversation history from metadata
    conversation_history: List[Dict[str, str]] = []
    metadata = state.get("metadata", {})
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])

    # If we already have a final answer, yield it
    final_answer = state.get("final_answer", "")
    if final_answer:
        yield final_answer
        return

    # Extract kb_context from observations if not set
    if not kb_context:
        observations = state.get("observations", [])
        for obs in observations:
            if obs.get("tool_name") == "kb_search" and obs.get("result"):
                result = obs["result"]
                if isinstance(result, list):
                    parts = []
                    for item in result[:3]:
                        if isinstance(item, dict):
                            content = item.get("content", item.get("text", ""))
                            if content:
                                parts.append(content)
                        elif isinstance(item, str) and item:
                            parts.append(item)
                    if parts:
                        kb_context = "\n\n".join(parts)
                elif isinstance(result, str) and len(result) > 50:
                    kb_context = result
                break

    # Generate KB response with streaming
    if kb_context:
        logger.info("[RESPOND NODE STREAM] Streaming KB response...")

        async for token in _generate_kb_response_stream(
            query=query,
            kb_context=kb_context,
            context=context,
            conversation_history=conversation_history,
        ):
            yield token

        return

    # Fallback: Yield fallback message
    logger.warning("[RESPOND NODE STREAM] No content to stream, using fallback")
    yield BLOCK_FALLBACK_MESSAGE
