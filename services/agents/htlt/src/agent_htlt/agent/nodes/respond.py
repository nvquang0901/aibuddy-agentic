"""Respond node for HTLT agent (KB-only mode) with proper message structure.

Supports LLM processing of QA Bank answers (like aibuddy-ai).
Includes streaming support for true end-to-end token streaming.
"""

import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

from agent_htlt.agent.state import HTLTLoopState
from agent_htlt.agent.context import AgentContext
from agent_htlt.formatting.timeline import format_timeline_response
from agent_commons.http.middleware import AgentLogger

logger = AgentLogger("agent_htlt.nodes.respond")

# Maximum conversation history to include
MAX_HISTORY_MESSAGES = 20

# QA Bank LLM prompt template (like aibuddy-ai)
QA_BANK_PROMPT_TEMPLATE = """Dựa trên thông tin sau đây, hãy trả lời câu hỏi của học sinh một cách tự nhiên, thân thiện và dễ hiểu.

Thông tin tham khảo:
{qa_bank_answer}

Câu hỏi của học sinh: {query}

Hãy trả lời bằng tiếng Việt, giữ nguyên các thông tin quan trọng từ nguồn tham khảo nhưng diễn đạt lại cho tự nhiên hơn."""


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


async def respond_node(state: HTLTLoopState) -> Dict[str, Any]:
    """Respond node: Generate final response with formatting (KB-only mode).

    In KB-only mode, this composes answer from KB results.
    Processes QA Bank answers through LLM (like aibuddy-ai).

    Args:
        state: Current agent state (must contain 'context' with AgentContext)

    Returns:
        State updates with formatted final_answer
    """
    start_time = time.time()

    logger.debug("=" * 40)
    logger.debug("[RESPOND NODE] Starting...")

    # Get dependencies from context
    context: Optional[AgentContext] = state.get("context")

    # Log input state
    kb_context = state.get('kb_context') or ''
    kb_results = state.get('kb_results') or []
    observations = state.get('observations') or []
    final_answer_val = state.get('final_answer') or ''

    # Check QA bank results
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    qa_bank_results = state.get("qa_bank_results", [])
    qa_bank_reference = state.get("qa_bank_reference")
    qa_bank_score = state.get("qa_bank_score", 0.0)

    logger.debug("[RESPOND NODE] Input state:")
    logger.debug(f"  - query: {state.get('normalized_query', '')}")
    logger.debug(f"  - kb_context: {len(kb_context)} chars")
    logger.debug(f"  - kb_results: {len(kb_results)} items")
    logger.debug(f"  - observations: {len(observations)} items")
    logger.debug(f"  - existing final_answer: {len(final_answer_val)} chars")
    logger.debug(f"  - qa_bank_used: {qa_bank_used}")
    logger.debug(f"  - qa_bank_from_orchestrator: {qa_bank_from_orchestrator}")
    logger.debug(f"  - qa_bank_results: {len(qa_bank_results)} items")
    logger.debug(f"  - qa_bank_score: {qa_bank_score:.3f}")

    # Get final answer if already present
    answer = state.get("final_answer") or ""
    query = state.get("normalized_query") or state.get("query", "")

    # Get conversation history for relevance checking
    metadata = state.get("metadata", {})
    conversation_history: List[Dict[str, str]] = []
    if isinstance(metadata, dict):
        conversation_history = metadata.get("conversation_history", [])

    # If no answer yet, check QA bank first, then generate from KB context
    llm_start = time.time()
    if not answer:
        # Priority 1: QA Bank answer from orchestrator (needs LLM processing)
        if qa_bank_from_orchestrator:
            qa_bank_answer = state.get("qa_bank_answer", "")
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
                    answer = await _process_qa_bank_with_llm(qa_bank_answer, query, context)
                    if answer and qa_bank_reference:
                        answer = f"{answer}\n\n{qa_bank_reference}"
                else:
                    logger.info("[RESPOND NODE] QA Bank answer not relevant to context, skipping")
        # Priority 2: QA Bank results from agent's own search
        elif qa_bank_used and qa_bank_results:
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
        else:
            logger.debug("[RESPOND NODE] No existing answer, generating from KB context...")
            answer = await _generate_kb_response(state, context)
            answer = answer or ""  # Ensure not None
    else:
        logger.debug("[RESPOND NODE] Using existing answer")
    llm_time_ms = (time.time() - llm_start) * 1000

    logger.debug(f"[RESPOND NODE] Generated answer: {len(answer)} chars")
    logger.debug(f"  - Preview: {answer[:300] if answer else 'EMPTY'}...")

    # Detect if response contains timeline
    has_timeline = _detect_timeline_content(answer)

    # Apply formatting
    config = context.config if context else None
    if config is None or config.timeline_formatting_enabled:
        if has_timeline:
            answer = format_timeline_response(answer)

    # Track latency
    respond_time_ms = (time.time() - start_time) * 1000

    return {
        "final_answer": answer,
        "is_complete": True,
        "has_timeline_content": has_timeline,
        "qa_bank_used": qa_bank_used,  # Track if QA bank was used
        "qa_bank_from_orchestrator": qa_bank_from_orchestrator,
        "latency_respond_ms": state.get("latency_respond_ms", 0.0) + respond_time_ms,
        "latency_llm_ms": state.get("latency_llm_ms", 0.0) + llm_time_ms,
    }


async def _generate_kb_response(state: HTLTLoopState, context: Optional[AgentContext]) -> str:
    """Generate response from KB context (KB-only mode) with proper message structure.

    Args:
        state: Current agent state
        context: AgentContext with dependencies

    Returns:
        Generated response string
    """
    kb_context = state.get("kb_context", "")
    query = state.get("normalized_query", "")
    grade = state.get("grade", 12)
    content_type = state.get("content_type", "history")
    time_period = state.get("time_period")

    logger.debug("[_generate_kb_response] Starting...")
    logger.debug(f"  - kb_context: {len(kb_context)} chars")
    logger.debug(f"  - query: {query}")
    logger.debug(f"  - grade: {grade}")
    logger.debug(f"  - content_type: {content_type}")
    logger.debug(f"  - time_period: {time_period}")

    # If we have KB context, use LLM to compose answer
    llm_core = context.llm_core if context else None
    logger.debug(f"  - llm_core available: {llm_core is not None}")

    if kb_context and llm_core:
        logger.debug("[_generate_kb_response] Has KB context + LLM, generating response...")
        try:
            from agent_htlt.agent.prompts.subject import (
                HTLT_SYSTEM_PROMPT,
                HTLT_POLITICS_PROMPT,
                get_grade_prompt,
                is_politics_content,
            )
            from llm_core import Message

            # Check for politics content
            is_politics = is_politics_content(query)
            if is_politics:
                logger.debug("[_generate_kb_response] Detected politics/sensitive content in query")

            # Build system prompt
            system_prompt = HTLT_SYSTEM_PROMPT.format(
                kb_context=kb_context,
                grade=grade,
                content_type=content_type,
            )

            # Add grade-specific prompt
            grade_prompt = get_grade_prompt(grade)
            if grade_prompt:
                system_prompt += f"\n\n{grade_prompt}"

            # Add politics-specific prompt if detected (like aibuddy-ai)
            if is_politics:
                system_prompt += f"\n\n{HTLT_POLITICS_PROMPT}"

            if time_period:
                system_prompt += f"\n\nFocus on the time period: {time_period}"

            # Add instruction to answer directly
            system_prompt += """

## Hướng dẫn:
Dựa vào thông tin tham khảo ở trên, hãy trả lời câu hỏi của học sinh một cách trực tiếp và đầy đủ.
Trả lời bằng tiếng Việt, phù hợp với trình độ của học sinh."""

            # Build messages array (like aibuddy-ai)
            messages: List[Message] = []
            messages.append(Message(role="system", content=system_prompt))

            # Get conversation history if available
            conversation_history: List[Dict[str, str]] = []
            if context and context.has_memory:
                try:
                    if hasattr(context, 'get_conversation_history'):
                        conversation_history = await context.get_conversation_history(MAX_HISTORY_MESSAGES)
                except Exception as hist_error:
                    logger.warning(f"Failed to get conversation history: {hist_error}")

            # Add conversation history
            for hist_msg in conversation_history[-MAX_HISTORY_MESSAGES:]:
                role = hist_msg.get("role", "user")
                content = hist_msg.get("content", "")
                if role in ["user", "assistant"] and content:
                    messages.append(Message(role=role, content=content))

            # Add current query
            messages.append(Message(role="user", content=query))

            # Generate response
            logger.debug(f"[_generate_kb_response] Calling LLM with {len(messages)} messages...")
            logger.debug(f"  - System prompt: {len(system_prompt)} chars")
            logger.debug(f"  - User query: {query}")

            chat_response = await llm_core.chat(
                messages=messages,
                max_tokens=1024,  # Keep responses concise
            )

            logger.debug(f"[_generate_kb_response] LLM response: {len(chat_response.content)} chars")
            logger.debug(f"  - Preview: {chat_response.content[:300]}...")

            return chat_response.content

        except Exception as e:
            logger.debug(f"[_generate_kb_response] LLM generation error: {e}")

    # Fallback: return KB context directly or generate fallback
    if kb_context:
        logger.debug(f"[_generate_kb_response] Fallback: returning KB context directly ({len(kb_context)} chars)")
        return kb_context

    logger.debug("[_generate_kb_response] No KB context, calling _generate_fallback...")
    return _generate_fallback(state)


def _generate_fallback(state: HTLTLoopState) -> str:
    """Generate fallback response when no KB context.

    Args:
        state: Current agent state

    Returns:
        Fallback response string
    """
    logger.debug("[_generate_fallback] Starting...")

    # First, check for kb_results directly in state (from auto-prefetch)
    kb_results = state.get("kb_results", [])
    logger.debug(f"  - kb_results from state: {len(kb_results)} items")

    # Check if we have observations
    observations = state.get("observations", [])
    logger.debug(f"  - observations: {len(observations)} items")

    if observations:
        # Try to find KB results from observations
        for obs in observations:
            if obs.get("tool_name") == "kb_search" and obs.get("result"):
                result = obs["result"]
                if isinstance(result, list):
                    kb_results.extend(result)
                elif isinstance(result, dict):
                    kb_results.append(result)

    if kb_results:
        # Format first few results
        parts = []
        for item in kb_results[:3]:
            if isinstance(item, dict):
                content = item.get("content", item.get("text", ""))
                if content:
                    parts.append(content)
            elif isinstance(item, str) and item:
                parts.append(item)
        if parts:
            return "\n\n".join(parts)

    # Check kb_context directly in state as last resort
    kb_context = state.get("kb_context", "")
    if kb_context and len(kb_context) > 50:  # Has meaningful content
        return kb_context

    # Check for errors
    error = state.get("error")
    if error:
        return f"Xin lỗi, tôi gặp lỗi khi xử lý câu hỏi của bạn: {error}"

    # Default fallback (KB-only behavior)
    return "Xin lỗi, tôi chỉ có thể trả lời các câu hỏi dựa trên cơ sở tri thức về Hành trình lý tưởng - Tuổi trẻ Việt Nam. Tôi không tìm thấy thông tin liên quan cho câu hỏi của bạn. Bạn có thể hỏi về các chủ đề khác trong phạm vi này không?"


def _detect_timeline_content(text: str) -> bool:
    """Detect if text contains timeline information.

    Args:
        text: Response text

    Returns:
        True if contains timeline
    """
    # Check for year patterns
    year_pattern = r'\b(1\d{3}|20\d{2})\b'
    years = re.findall(year_pattern, text)

    # If has multiple years, likely a timeline
    if len(years) >= 3:
        return True

    # Check for timeline keywords
    timeline_keywords = [
        "năm", "thời kỳ", "giai đoạn", "thế kỷ",
        "sự kiện", "timeline", "chronology"
    ]

    keyword_count = sum(1 for kw in timeline_keywords if kw in text.lower())

    return keyword_count >= 2 and len(years) >= 2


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
    state: HTLTLoopState,
    context: Optional[AgentContext],
) -> AsyncGenerator[str, None]:
    """Stream KB response tokens from LLM."""
    kb_context = state.get("kb_context", "")
    query = state.get("normalized_query", "")
    grade = state.get("grade", 12)
    content_type = state.get("content_type", "history")
    time_period = state.get("time_period")

    llm_core = context.llm_core if context else None

    if not kb_context or not llm_core:
        yield _generate_fallback(state)
        return

    try:
        from agent_htlt.agent.prompts.subject import (
            HTLT_SYSTEM_PROMPT,
            HTLT_POLITICS_PROMPT,
            get_grade_prompt,
            is_politics_content,
        )
        from llm_core import Message

        is_politics = is_politics_content(query)

        system_prompt = HTLT_SYSTEM_PROMPT.format(
            kb_context=kb_context,
            grade=grade,
            content_type=content_type,
        )

        grade_prompt = get_grade_prompt(grade)
        if grade_prompt:
            system_prompt += f"\n\n{grade_prompt}"

        if is_politics:
            system_prompt += f"\n\n{HTLT_POLITICS_PROMPT}"

        if time_period:
            system_prompt += f"\n\nFocus on the time period: {time_period}"

        system_prompt += """

## Hướng dẫn:
Dựa vào thông tin tham khảo ở trên, hãy trả lời câu hỏi của học sinh một cách trực tiếp và đầy đủ.
Trả lời bằng tiếng Việt, phù hợp với trình độ của học sinh."""

        messages: List[Message] = []
        messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=query))

        async for token in llm_core.stream_chat(messages=messages, max_tokens=1024):
            yield token

    except Exception as e:
        logger.warning(f"[RESPOND NODE STREAM] LLM streaming failed: {e}")
        yield kb_context or _generate_fallback(state)


async def respond_node_stream(state: HTLTLoopState) -> AsyncGenerator[str, None]:
    """Streaming respond node: Stream final response tokens.

    Unlike respond_node which returns full response, this yields tokens
    as they're generated from LLM for true end-to-end streaming.

    Args:
        state: Current agent state

    Yields:
        Response tokens as strings
    """
    context: Optional[AgentContext] = state.get("context")
    qa_bank_from_orchestrator = state.get("qa_bank_from_orchestrator", False)
    qa_bank_used = state.get("qa_bank_used", False)
    qa_bank_results = state.get("qa_bank_results", [])
    query = state.get("normalized_query") or state.get("query", "")

    logger.info("[RESPOND NODE STREAM] Starting streaming response")

    # Priority 0: If respond_node already generated final_answer, use it directly
    # This ensures consistency between streaming and non-streaming responses
    existing_answer = state.get("final_answer", "")
    if existing_answer and len(existing_answer) > 50:
        logger.info(f"[RESPOND NODE STREAM] Using existing final_answer: {len(existing_answer)} chars")
        yield existing_answer
        return

    # Get conversation history for relevance checking
    metadata = state.get("metadata", {})
    conversation_history: List[Dict[str, str]] = []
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
    if qa_bank_used and qa_bank_results:
        best_result = qa_bank_results[0]
        result_metadata = best_result.get("metadata", {})
        answer = result_metadata.get("answer", "") or best_result.get("content", "")
        qa_bank_reference = state.get("qa_bank_reference")

        if answer:
            if qa_bank_reference:
                answer = f"{answer}\n\n{qa_bank_reference}"
            yield answer
            return

    # Case 3: Extract kb_context from observations if not already in state
    kb_context = state.get("kb_context", "")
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
                        logger.info(f"[RESPOND NODE STREAM] Extracted kb_context from observations: {len(kb_context)} chars")
                elif isinstance(result, str) and len(result) > 50:
                    kb_context = result
                    logger.info(f"[RESPOND NODE STREAM] Using string result as kb_context: {len(kb_context)} chars")
                break

    # Case 4: Generate KB response with streaming
    if kb_context:
        # Create modified state with kb_context
        state_with_kb = dict(state)
        state_with_kb["kb_context"] = kb_context
        async for token in _generate_kb_response_stream(state_with_kb, context):
            yield token
    else:
        async for token in _generate_kb_response_stream(state, context):
            yield token
