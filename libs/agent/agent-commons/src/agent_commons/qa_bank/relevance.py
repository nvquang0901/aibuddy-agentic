"""QA Bank relevance checker for conversation context.

This module provides functionality to check if a QA Bank answer is relevant
to the current conversation context before using it. This prevents the issue
where QA Bank answers are used even when they don't match the conversation flow.

Example problem this solves:
- User: "dạy tôi vật lý lượng tử"
- User: "từng thứ 1" (meaning: first thing in quantum physics)
- QA Bank matches "từng thứ 1" with "Bài 1" → Returns "Tổ quốc và Đảng" (wrong!)

With relevance check, the system detects the mismatch and skips QA Bank,
allowing LLM to generate a proper context-aware response.
"""

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Prompt for LLM relevance check
RELEVANCE_CHECK_PROMPT = """Kiểm tra xem câu trả lời từ ngân hàng câu hỏi có phù hợp với ngữ cảnh hội thoại không.

## Lịch sử hội thoại gần đây:
{conversation_summary}

## Câu hỏi hiện tại của học sinh:
{query}

## Câu trả lời từ ngân hàng câu hỏi:
{qa_bank_answer_preview}

## Yêu cầu:
Xác định xem câu trả lời từ ngân hàng có liên quan đến CHỦ ĐỀ đang được thảo luận trong hội thoại không.
- Nếu hội thoại đang nói về chủ đề A mà câu trả lời lại về chủ đề B hoàn toàn khác → KHÔNG
- Nếu câu trả lời phù hợp với ngữ cảnh đang thảo luận → CÓ

Chỉ trả lời một từ: CÓ hoặc KHÔNG"""


def _summarize_conversation(history: List[Dict[str, str]], max_messages: int = 5) -> str:
    """Create a brief summary of recent conversation for context.

    Args:
        history: List of conversation messages [{"role": "user/assistant", "content": "..."}]
        max_messages: Maximum number of recent messages to include

    Returns:
        Formatted conversation summary string
    """
    if not history:
        return "(Không có lịch sử hội thoại)"

    recent = history[-max_messages:]
    lines = []
    for msg in recent:
        role = "Học sinh" if msg.get("role") == "user" else "AI Buddy"
        content = msg.get("content", "")[:150]  # Truncate long messages
        if len(msg.get("content", "")) > 150:
            content += "..."
        lines.append(f"- {role}: {content}")

    return "\n".join(lines)


def _is_specific_query(query: str) -> bool:
    """Check if query is specific enough to trust QA Bank match.

    Specific queries have clear identifiers like:
    - Lesson/class numbers: "Bài 5 lớp 10"
    - Proper nouns or technical terms
    - Long, detailed queries

    Args:
        query: User query string

    Returns:
        True if query is specific, False if ambiguous
    """
    normalized = query.lower().strip()

    # Pattern 1: Has lesson/class reference
    lesson_pattern = r'\b(bài|chương|lớp|tiết)\s*\d+'
    if re.search(lesson_pattern, normalized):
        return True

    # Pattern 2: Query is long enough (likely specific)
    if len(normalized.split()) >= 8:
        return True

    # Pattern 3: Contains quoted text (specific reference)
    if '"' in query or "'" in query:
        return True

    # Pattern 4: Contains specific technical terms with numbers
    tech_pattern = r'\b(python|java|c\+\+|html|css|javascript|ai|ml|api)\b'
    if re.search(tech_pattern, normalized):
        return True

    return False


def _is_greeting(query: str) -> bool:
    """Check if query is a greeting message.

    Greetings should not use QA Bank - they need a friendly response.

    Args:
        query: User query string

    Returns:
        True if query is a greeting
    """
    normalized = query.lower().strip()

    greeting_patterns = [
        r'^(chào|xin chào|hello|hi|hey)\b',
        r'^(chào bạn|chào ai|chào buddy|xin chào bạn)\b',
        r'^(hi bạn|hello bạn|hey bạn)\b',
        r'^(ê|ơi|này)\b',
        r'^(good morning|good afternoon|good evening)\b',
        r'^(buổi sáng tốt lành|chào buổi sáng)\b',
    ]

    for pattern in greeting_patterns:
        if re.search(pattern, normalized):
            return True

    # Also check if entire query is just a greeting word
    greeting_words = [
        "chào", "xin chào", "hello", "hi", "hey",
        "chào bạn", "chào ai buddy", "xin chào bạn",
    ]
    if normalized in greeting_words:
        return True

    return False


def _is_ambiguous_query(query: str) -> bool:
    """Check if query is ambiguous and needs context to understand.

    Ambiguous queries include:
    - Short phrases like "cái đó", "thứ 1", "như thế nào"
    - Pronouns and references: "nó", "điều này", "cái này"
    - Follow-up questions: "tiếp theo", "còn gì nữa"
    - Action/navigation intents: "dừng", "thoát", "không muốn xem nữa"

    Args:
        query: User query string

    Returns:
        True if query is ambiguous, False otherwise
    """
    normalized = query.lower().strip()

    # Very short queries are likely ambiguous
    if len(normalized.split()) <= 3:
        return True

    # Pronoun/reference patterns
    ambiguous_patterns = [
        r'\b(cái đó|điều đó|thứ đó|cái này|điều này|thứ này)\b',
        r'\b(nó|họ|chúng|những cái đó|những thứ đó)\b',
        r'\b(như thế nào|thế nào|sao)\b',
        r'\b(tiếp theo|tiếp|còn gì|gì nữa|thêm)\b',
        r'\b(từng (thứ|cái|điều|bước))\b',
        r'^(thứ|cái|điều|bước)\s*\d+',  # "thứ 1", "cái 2", etc.
        # Action/navigation intents - these are context-dependent, not educational questions
        r'\b(không muốn|không cần|không thích).*(xem|học|làm|tiếp).*nữa\b',
        r'\b(dừng|dừng lại|thoát|hủy|bỏ|kết thúc|ngừng)\b',
        r'\b(quay lại|trở lại|back|exit|stop|cancel)\b',
        r'\b(đủ rồi|thôi|xong rồi|ok rồi)\b',
    ]

    for pattern in ambiguous_patterns:
        if re.search(pattern, normalized):
            return True

    return False


async def _llm_relevance_check(
    qa_bank_answer: str,
    query: str,
    conversation_history: List[Dict[str, str]],
    llm_core: Any,
) -> bool:
    """Use LLM to check if QA Bank answer is relevant to conversation.

    Args:
        qa_bank_answer: Answer from QA Bank
        query: Current user query
        conversation_history: Previous conversation messages
        llm_core: LLM core client for making requests

    Returns:
        True if relevant, False if not
    """
    # Build prompt
    conversation_summary = _summarize_conversation(conversation_history)
    qa_preview = qa_bank_answer[:300]
    if len(qa_bank_answer) > 300:
        qa_preview += "..."

    prompt = RELEVANCE_CHECK_PROMPT.format(
        conversation_summary=conversation_summary,
        query=query,
        qa_bank_answer_preview=qa_preview,
    )

    try:
        # Use simple message format for LLM
        messages = [{"role": "user", "content": prompt}]

        # Call LLM with low token limit for fast response
        response = await llm_core.generate(messages, max_tokens=10)

        if response and hasattr(response, 'content'):
            answer = response.content.strip().upper()
            logger.debug(f"[RELEVANCE CHECK] LLM response: {answer}")

            # Parse response
            if "CÓ" in answer or "YES" in answer:
                return True
            elif "KHÔNG" in answer or "NO" in answer:
                return False
            else:
                # Unclear response, default to skip QA Bank
                logger.warning(f"[RELEVANCE CHECK] Unclear LLM response: {answer}, skipping QA Bank")
                return False

    except Exception as e:
        logger.warning(f"[RELEVANCE CHECK] LLM call failed: {e}, skipping QA Bank")
        return False

    return False


async def check_qa_bank_relevance(
    qa_bank_answer: str,
    query: str,
    conversation_history: List[Dict[str, str]],
    llm_core: Optional[Any] = None,
    timeout_seconds: float = 2.0,
) -> bool:
    """Check if QA Bank answer is relevant to conversation context.

    This is the main entry point for relevance checking. It uses a hybrid approach:
    1. Fast heuristic checks first (no LLM needed)
    2. LLM check for ambiguous cases

    Args:
        qa_bank_answer: Answer from QA Bank
        query: Current user query
        conversation_history: Previous conversation messages [{"role": "user/assistant", "content": "..."}]
        llm_core: Optional LLM core client for making requests
        timeout_seconds: Timeout for LLM check (default 2 seconds)

    Returns:
        True if relevant (use QA Bank), False if not (skip QA Bank)
    """
    # Fast path 0: Greetings should never use QA Bank
    if _is_greeting(query):
        logger.debug("[RELEVANCE CHECK] Greeting detected - skipping QA Bank")
        return False

    # Fast path 1: No history = first message = check if it's educational
    if not conversation_history:
        logger.debug("[RELEVANCE CHECK] No history, first message - using QA Bank")
        return True

    # Fast path 2: Query is very specific (has clear identifiers)
    if _is_specific_query(query):
        logger.debug("[RELEVANCE CHECK] Specific query detected - using QA Bank")
        return True

    # Fast path 3: Query is NOT ambiguous and has no history overlap issues
    if not _is_ambiguous_query(query):
        logger.debug("[RELEVANCE CHECK] Non-ambiguous query - using QA Bank")
        return True

    # Need LLM check for ambiguous queries with conversation history
    logger.info(f"[RELEVANCE CHECK] Ambiguous query detected, checking relevance with LLM")

    if not llm_core:
        # No LLM available, safe default: skip QA Bank
        logger.warning("[RELEVANCE CHECK] No LLM available for ambiguous query, skipping QA Bank")
        return False

    # LLM check with timeout
    try:
        result = await asyncio.wait_for(
            _llm_relevance_check(qa_bank_answer, query, conversation_history, llm_core),
            timeout=timeout_seconds
        )
        logger.info(f"[RELEVANCE CHECK] LLM check result: {'relevant' if result else 'not relevant'}")
        return result

    except asyncio.TimeoutError:
        logger.warning(f"[RELEVANCE CHECK] LLM check timeout ({timeout_seconds}s), skipping QA Bank")
        return False

    except Exception as e:
        logger.warning(f"[RELEVANCE CHECK] LLM check error: {e}, skipping QA Bank")
        return False
