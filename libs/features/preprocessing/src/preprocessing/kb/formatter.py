"""
KB Result Formatter
Formats search results for injection into prompts
"""
from typing import List, Dict, Any


def format_single_result(result: Dict[str, Any], index: int = 1) -> str:
    """
    Format a single search result.

    Args:
        result: Search result dict
        index: Result number (1-based)

    Returns:
        Formatted result string
    """
    title = result.get("title", "Untitled")
    content = result.get("content", "")
    score = result.get("score", 0.0)
    source = result.get("source", "")

    lines = [f"[{index}] {title}"]

    if score:
        lines[0] += f" (relevance: {score:.2f})"

    if content:
        # Truncate long content
        max_content_length = 500
        if len(content) > max_content_length:
            content = content[:max_content_length] + "..."
        lines.append(content)

    if source:
        lines.append(f"Source: {source}")

    return "\n".join(lines)


def format_search_results(
    results: List[Dict[str, Any]],
    max_results: int = 5,
    include_header: bool = True,
) -> str:
    """
    Format multiple search results for prompt injection.

    Args:
        results: List of search result dicts
        max_results: Maximum results to include
        include_header: Whether to include header text

    Returns:
        Formatted results string
    """
    if not results:
        return ""

    formatted_parts = []

    if include_header:
        formatted_parts.append("### Thông tin tham khảo liên quan:\n")

    # Limit results
    results_to_format = results[:max_results]

    for i, result in enumerate(results_to_format, 1):
        formatted_parts.append(format_single_result(result, i))

    return "\n\n".join(formatted_parts)


def format_context_for_prompt(
    kb_results: List[Dict[str, Any]],
    intent: str,
    hints_given: int = 0,
    max_hints: int = 3,
    subject: str = "",
    grade: int = 12,
) -> str:
    """
    Format full context for prompt injection.

    Args:
        kb_results: KB search results
        intent: Detected intent
        hints_given: Number of hints already given
        max_hints: Maximum hints allowed
        subject: Subject code
        grade: Student grade level

    Returns:
        Formatted context string
    """
    parts = []

    # Add KB context if available
    if kb_results:
        kb_text = format_search_results(kb_results)
        parts.append(kb_text)

    # Add hint status if applicable
    if hints_given > 0 or max_hints > 0:
        parts.append(f"\n### Hint Status: {hints_given}/{max_hints} hints used")

    # Add student info
    if grade:
        parts.append(f"\n### Student Grade: {grade}")

    return "\n".join(parts)
