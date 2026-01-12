"""Helper functions for reason nodes.

Provides shared helper functions used in reason nodes across ReAct agents.
"""

from typing import Any, Dict, List, Optional

# Politics-related keywords (Vietnamese)
POLITICS_KEYWORDS = [
    "chính trị",
    "đảng",
    "chủ nghĩa",
    "cách mạng",
    "quốc hội",
    "chính phủ",
    "tổng thống",
    "thủ tướng",
    "bầu cử",
    "đảng cộng sản",
    "đảng phái",
    "chế độ",
    "độc tài",
    "dân chủ",
    "tự do",
    "nhân quyền",
    "biểu tình",
    "đấu tranh",
    "phong trào",
]


def should_use_direct_answer(
    kb_context: str,
    threshold: int = 500,
    min_relevance_score: float = 0.7,
    kb_results: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Determine if direct answer mode should be used.

    Direct answer mode skips the full ReAct loop when KB context is sufficient.
    This improves response time for straightforward questions.

    Args:
        kb_context: Formatted KB context string
        threshold: Minimum character length for sufficient context
        min_relevance_score: Minimum average relevance score of KB results
        kb_results: Optional list of KB results with scores

    Returns:
        True if direct answer mode should be used
    """
    # Check context length
    if len(kb_context) < threshold:
        return False

    # Check relevance scores if available
    if kb_results:
        scores = [
            r.get("score", r.get("relevance_score", 0))
            for r in kb_results
            if isinstance(r, dict)
        ]
        if scores:
            avg_score = sum(scores) / len(scores)
            if avg_score < min_relevance_score:
                return False

    return True


def detect_politics_topic(query: str) -> bool:
    """Detect if query is about politics.

    Used for applying special handling or refusal for political topics.

    Args:
        query: User query string

    Returns:
        True if query appears to be about politics
    """
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in POLITICS_KEYWORDS)


def build_conversation_context(
    messages: List[Dict[str, Any]],
    max_messages: int = 20,
    include_system: bool = False,
) -> str:
    """Build conversation history context string.

    Args:
        messages: List of message dicts with 'role' and 'content' keys
        max_messages: Maximum number of recent messages to include
        include_system: Whether to include system messages

    Returns:
        Formatted conversation context string
    """
    if not messages:
        return ""

    # Filter and limit messages
    filtered = []
    for msg in messages:
        role = msg.get("role", "")
        if not include_system and role == "system":
            continue
        filtered.append(msg)

    # Take recent messages
    recent = filtered[-max_messages:] if len(filtered) > max_messages else filtered

    # Format
    lines = []
    for msg in recent:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if role == "user":
            lines.append(f"Học sinh: {content}")
        elif role == "assistant":
            lines.append(f"Gia sư: {content}")
        else:
            lines.append(f"{role}: {content}")

    return "\n".join(lines)


def extract_kb_context(
    kb_results: List[Dict[str, Any]],
    max_results: int = 5,
    max_length: int = 3000,
) -> str:
    """Extract formatted KB context from results.

    Args:
        kb_results: List of KB result dicts
        max_results: Maximum number of results to include
        max_length: Maximum total character length

    Returns:
        Formatted KB context string
    """
    if not kb_results:
        return ""

    context_parts = []
    total_length = 0

    for result in kb_results[:max_results]:
        if not isinstance(result, dict):
            continue

        # Extract content
        content = result.get("content", result.get("text", ""))
        if not content:
            continue

        # Check length limit
        if total_length + len(content) > max_length:
            # Truncate to fit
            remaining = max_length - total_length
            if remaining > 100:  # Only add if meaningful amount remains
                content = content[:remaining] + "..."
            else:
                break

        context_parts.append(content)
        total_length += len(content)

    return "\n\n---\n\n".join(context_parts)


def format_kb_metadata(
    result: Dict[str, Any],
    include_score: bool = False,
) -> str:
    """Format KB result metadata for display.

    Args:
        result: KB result dict
        include_score: Whether to include relevance score

    Returns:
        Formatted metadata string
    """
    parts = []

    # Source/title
    source = result.get("source", result.get("title", ""))
    if source:
        parts.append(f"Nguồn: {source}")

    # Grade/class
    grade = result.get("grade", result.get("class", result.get("lop", "")))
    if grade:
        parts.append(f"Lớp: {grade}")

    # Score
    if include_score:
        score = result.get("score", result.get("relevance_score", 0))
        if score:
            parts.append(f"Độ liên quan: {score:.2f}")

    return " | ".join(parts)
