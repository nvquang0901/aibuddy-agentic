"""Respond node for VHNT agent ReAct loop.

Uses shared base_respond_node from agent-commons with VHNT-specific formatters.
Supports LLM processing of QA Bank answers (like aibuddy-ai).
Includes streaming support for true end-to-end token streaming.
"""

from typing import Any, AsyncGenerator, Dict, List, Callable, Optional

# Import shared respond node from agent-commons
from agent_commons.react.nodes import base_respond_node
from agent_commons.http.middleware import AgentLogger

from agent_vhnt.agent.state import VHNTLoopState
from agent_vhnt.agent.context import AgentContext
from agent_vhnt.formatting.poetry import format_poetry
from agent_vhnt.formatting.citations import format_citations

logger = AgentLogger("agent_vhnt.nodes.respond")

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20

# VHNT-specific fallback message
VHNT_FALLBACK_MESSAGE = (
    "Xin lỗi, tôi không thể tìm được câu trả lời cho câu hỏi của bạn. "
    "Bạn có thể diễn đạt lại hoặc hỏi câu hỏi cụ thể hơn không?"
)

# QA Bank LLM prompt template (like aibuddy-ai)
QA_BANK_PROMPT_TEMPLATE = """Dựa trên thông tin sau đây, hãy trả lời câu hỏi của học sinh một cách tự nhiên, thân thiện và dễ hiểu.

Thông tin tham khảo:
{qa_bank_answer}

Câu hỏi của học sinh: {query}

Hãy trả lời bằng tiếng Việt, giữ nguyên các thông tin quan trọng từ nguồn tham khảo nhưng diễn đạt lại cho tự nhiên hơn."""

# System prompt template for KB-based response
VHNT_KB_SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập thân thiện cho học sinh về Văn học - Nghệ thuật.

## Thông tin tham khảo:
{kb_context}

## Hướng dẫn:
- Trả lời câu hỏi dựa trên thông tin tham khảo
- Sử dụng ngôn ngữ phù hợp với học sinh
- Giữ nguyên định dạng thơ, câu đối nếu có
- Trích dẫn nguồn tài liệu khi cần thiết
- Trả lời bằng tiếng Việt"""


async def _process_qa_bank_with_llm_stream(
    qa_bank_answer: str,
    query: str,
    context: AgentContext,
) -> AsyncGenerator[str, None]:
    """Stream QA Bank answer processing through LLM."""
    if not context or not context.llm_core:
        yield qa_bank_answer
        return

    try:
        from llm_core import Message

        prompt = QA_BANK_PROMPT_TEMPLATE.format(
            qa_bank_answer=qa_bank_answer,
            query=query,
        )

        messages = [Message(role="user", content=prompt)]

        async for token in context.llm_core.stream_chat(messages=messages):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM streaming failed: {e}")
        yield qa_bank_answer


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

        system_prompt = VHNT_KB_SYSTEM_PROMPT.format(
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


async def _process_qa_bank_with_llm(
    qa_bank_answer: str,
    query: str,
    context: AgentContext,
) -> str:
    """Process QA Bank answer through LLM for natural response (like aibuddy-ai).

    Args:
        qa_bank_answer: Raw QA Bank answer
        query: Original user query
        context: Agent context with LLM

    Returns:
        LLM-processed answer
    """
    if not context or not context.llm_core:
        logger.debug("[RESPOND NODE] No LLM available, returning raw QA Bank answer")
        return qa_bank_answer

    try:
        prompt = QA_BANK_PROMPT_TEMPLATE.format(
            qa_bank_answer=qa_bank_answer,
            query=query,
        )

        # Build messages list for LLM (generate expects list of dict)
        messages = [
            {"role": "user", "content": prompt}
        ]

        logger.debug("[RESPOND NODE] Processing QA Bank answer through LLM...")
        response = await context.llm_core.generate(messages)

        if response and response.content:
            logger.debug(f"[RESPOND NODE] LLM processed QA Bank answer: {len(response.content)} chars")
            return response.content
        else:
            return qa_bank_answer

    except Exception as e:
        logger.warning(f"[RESPOND NODE] LLM processing failed: {e}, using raw answer")
        return qa_bank_answer


def _extract_qa_bank_answer(state: Dict[str, Any]) -> Optional[str]:
    """Extract answer from QA bank results if available.

    VHNT-specific logic for handling QA bank answers.

    Args:
        state: Current agent state

    Returns:
        QA bank answer string if available, None otherwise
    """
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_results = state.get("qa_bank_results", [])
    qa_bank_reference = state.get("qa_bank_reference")
    qa_bank_score = state.get("qa_bank_score", 0.0)

    logger.debug(f"[RESPOND NODE] qa_bank_used: {qa_bank_used}, score: {qa_bank_score:.3f}")

    if not qa_bank_used or not qa_bank_results:
        return None

    # Use QA bank answer
    logger.debug("[RESPOND NODE] Using QA bank answer...")
    best_result = qa_bank_results[0]
    metadata = best_result.get("metadata", {})

    # Try to get answer from metadata first, then content
    answer = metadata.get("answer", "")
    if not answer:
        answer = best_result.get("content", "")

    logger.debug(f"[RESPOND NODE] QA bank answer: {len(answer)} chars")

    # Add reference citation if available
    if answer and qa_bank_reference:
        answer = f"{answer}\n\n{qa_bank_reference}"
        logger.debug("[RESPOND NODE] Added reference citation")

    return answer if answer else None


def _get_vhnt_formatters(context: Optional[Any]) -> List[Callable[[str], str]]:
    """Get VHNT-specific formatters based on config.

    Args:
        context: Agent context with config

    Returns:
        List of formatter functions to apply
    """
    formatters: List[Callable[[str], str]] = []
    config = context.config if context else None

    # Apply poetry formatting if enabled
    if config is None or config.poetry_formatting_enabled:
        formatters.append(format_poetry)

    # Apply citation formatting if enabled
    if config is None or config.citation_formatting_enabled:
        formatters.append(format_citations)

    return formatters


async def respond_node(state: VHNTLoopState) -> Dict[str, Any]:
    """Respond node: Generate final response with VHNT-specific formatting.

    Uses shared base_respond_node from agent-commons with VHNT formatters.
    Includes VHNT-specific QA bank answer handling.
    Processes QA Bank answers through LLM (like aibuddy-ai).

    Args:
        state: Current agent state

    Returns:
        State updates with formatted final_answer
    """
    state_dict = dict(state)
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    context: Optional[AgentContext] = state.get("context")

    # Get conversation history for relevance checking
    metadata = state.get("metadata", {})
    conversation_history: List[Dict[str, str]] = []
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])

    # Check for QA Bank answer from orchestrator (needs LLM processing)
    if qa_bank_from_orchestrator and not state_dict.get("final_answer"):
        qa_bank_answer = state.get("qa_bank_answer", "")
        qa_bank_reference = state.get("qa_bank_reference")
        query = state.get("normalized_query") or state.get("query", "")

        if qa_bank_answer:
            # Check relevance before using QA Bank answer
            from agent_commons.qa_bank.relevance import check_qa_bank_relevance

            is_relevant = await check_qa_bank_relevance(
                qa_bank_answer=qa_bank_answer,
                query=query,
                conversation_history=conversation_history,
                llm_core=context.llm_core if context else None,
            )

            if is_relevant:
                logger.debug("[RESPOND NODE] QA Bank answer is relevant, processing through LLM...")

                # Process through LLM (like aibuddy-ai)
                processed_answer = await _process_qa_bank_with_llm(
                    qa_bank_answer=qa_bank_answer,
                    query=query,
                    context=context,
                )

                # Add reference after LLM processing
                if processed_answer and qa_bank_reference:
                    processed_answer = f"{processed_answer}\n\n{qa_bank_reference}"

                state_dict["final_answer"] = processed_answer
                logger.debug("[RESPOND NODE] Set final_answer from LLM-processed QA Bank")
            else:
                logger.info("[RESPOND NODE] QA Bank answer not relevant to context, skipping")
                state_dict["qa_bank_used"] = False
                state_dict["qa_bank_from_orchestrator"] = False

    # Fallback: Check QA bank results from agent's own search
    if not state_dict.get("final_answer"):
        qa_bank_answer = _extract_qa_bank_answer(state_dict)
        if qa_bank_answer:
            state_dict["final_answer"] = qa_bank_answer

    # Get VHNT-specific formatters
    formatters = _get_vhnt_formatters(context)

    # Use shared respond node with VHNT formatters
    result = await base_respond_node(
        state=state_dict,
        formatters=formatters,
        fallback_message=VHNT_FALLBACK_MESSAGE,
    )

    # Add VHNT-specific tracking
    result["qa_bank_used"] = qa_bank_used
    result["qa_bank_from_orchestrator"] = qa_bank_from_orchestrator

    return result


async def respond_node_stream(state: VHNTLoopState) -> AsyncGenerator[str, None]:
    """Streaming respond node: Stream final response tokens.

    Unlike respond_node which returns full response, this yields tokens
    as they're generated from LLM for true end-to-end streaming.

    Args:
        state: Current agent state

    Yields:
        Response tokens as strings
    """
    state_dict = dict(state)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    context: Optional[AgentContext] = state.get("context")
    query = state.get("normalized_query") or state.get("query", "")
    kb_context = state.get("kb_context", "")

    logger.info("[RESPOND NODE STREAM] Starting streaming response")

    # Priority 0: Check if final_answer was already set by reason_node
    # This handles Direct Answer Mode and ReAct Final Answer
    final_answer = state.get("final_answer", "")
    if final_answer:
        logger.info(f"[RESPOND NODE STREAM] Using final_answer from state: {len(final_answer)} chars")
        # Apply VHNT-specific formatters
        formatters = _get_vhnt_formatters(context)
        formatted_answer = final_answer
        for formatter in formatters:
            try:
                formatted_answer = formatter(formatted_answer)
            except Exception as e:
                logger.warning(f"[RESPOND NODE STREAM] Formatter error: {e}")
        yield formatted_answer
        return

    # Get conversation history from metadata
    conversation_history: List[Dict[str, str]] = []
    metadata = state.get("metadata", {})
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])

    # Case 1: QA Bank answer from orchestrator - check relevance first
    if qa_bank_from_orchestrator:
        qa_bank_answer = state.get("qa_bank_answer", "")
        qa_bank_reference = state.get("qa_bank_reference")

        if qa_bank_answer:
            # Check relevance before using QA Bank answer
            from agent_commons.qa_bank.relevance import check_qa_bank_relevance

            is_relevant = await check_qa_bank_relevance(
                qa_bank_answer=qa_bank_answer,
                query=query,
                conversation_history=conversation_history,
                llm_core=context.llm_core if context else None,
            )

            if is_relevant:
                logger.info("[RESPOND NODE STREAM] QA Bank answer is relevant, streaming through LLM...")

                async for token in _process_qa_bank_with_llm_stream(
                    qa_bank_answer=qa_bank_answer,
                    query=query,
                    context=context,
                ):
                    yield token

                if qa_bank_reference:
                    yield f"\n\n{qa_bank_reference}"

                return
            else:
                logger.info("[RESPOND NODE STREAM] QA Bank answer not relevant to context, skipping")

    # Case 2: QA bank results from agent's own search
    qa_bank_answer = _extract_qa_bank_answer(state_dict)
    if qa_bank_answer:
        yield qa_bank_answer
        return

    # Case 3: Extract kb_context from observations if not set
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

    # Case 4: Generate KB response with streaming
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
    yield VHNT_FALLBACK_MESSAGE
