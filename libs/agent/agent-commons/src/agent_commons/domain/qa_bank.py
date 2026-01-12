"""
QA Bank Search Utilities for Agent Commons.

Provides shared QA bank search logic that can be used by all subject agents.
Migrated from agent-base/nodes/qa_bank.py.
"""

import ast
import json
import time
from typing import Any, Dict, List, Optional, TypedDict, Protocol, runtime_checkable

from agent_commons.utils.logging import get_logger

logger = get_logger(__name__)


# Import from centralized source (core.constants)
try:
    from core.constants import SUBJECT_MAP as SUBJECT_NAME_MAP, NO_REFERENCE_TYPES
    EXCLUDED_QA_TYPES = list(NO_REFERENCE_TYPES)
except ImportError:
    # Fallback for environments without core library
    logger.warning("core.constants not available, using local SUBJECT_NAME_MAP")
    SUBJECT_NAME_MAP = {
        "vhnt": "Giáo dục văn hóa - nghệ thuật",
        "sd": "Sống đẹp theo gương Bác Hồ",
        "sđ": "Sống đẹp theo gương Bác Hồ",  # Vietnamese đ variant
        "htlt": "Hành trình lí tưởng - Tuổi trẻ Việt Nam",
        "ttnt": "Trí tuệ nhân tạo",
        "block": "Block Studio",
    }
    EXCLUDED_QA_TYPES = [
        "extract_from_book_bonus",
        "extract_from_aibuddy",
        "extract_from_block",
        "extract_from_sense",
    ]


@runtime_checkable
class MCPClientProtocol(Protocol):
    """Protocol for MCP client that supports tool calls."""

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call an MCP tool."""
        ...


class QABankResult(TypedDict, total=False):
    """Result from QA bank search."""
    qa_bank_results: List[Dict[str, Any]]
    qa_bank_score: float
    qa_bank_used: bool
    qa_bank_reference: Optional[str]
    latency_qa_bank_ms: float


def dynamic_threshold_qa_bank(
    query: str,
    base_threshold: float = 0.82,
    min_thresh: float = 0.7,
    max_thresh: float = 0.9,
    short_query_chars: int = 20,
    adjustment_step: float = 0.02,
) -> float:
    """
    Dynamically adjusts the similarity threshold for QA bank searches
    based on query length. (Matching aibuddy-ai logic)

    Logic (aibuddy-ai uses WORD count for threshold adjustment):
    - Short queries (<=20 words): threshold + 0.02 (more strict)
    - Long queries (>20 words): threshold - 0.02 (more lenient)

    Args:
        query: The search query
        base_threshold: Base threshold (default: 0.82)
        min_thresh: Minimum threshold (default: 0.7)
        max_thresh: Maximum threshold (default: 0.9)
        short_query_chars: Character count threshold for short queries (default: 20)
        adjustment_step: Threshold adjustment step (default: 0.02)

    Returns:
        Adjusted threshold value clamped to [min_thresh, max_thresh]
    """
    # aibuddy-ai uses WORD count for threshold adjustment
    query_word_count = len(query.split())

    if query_word_count <= 20:
        adjusted = base_threshold + adjustment_step
    else:
        adjusted = base_threshold - adjustment_step

    adjusted = max(min_thresh, min(max_thresh, adjusted))

    logger.debug(
        "qa_bank_dynamic_threshold",
        query_word_count=query_word_count,
        base_threshold=base_threshold,
        adjusted_threshold=adjusted,
    )

    return adjusted


def generate_reference(
    metadata: Dict[str, Any],
    score: float,
    threshold: float,
    query: str = "",
    reference_score_offset: float = 0.02,
) -> Optional[str]:
    """
    Generate reference citation string if conditions are met.
    (Matching aibuddy-ai logic)

    Conditions:
    1. Score >= threshold + reference_score_offset (dynamic: +0.02 for short queries)
    2. kb_id != 0
    3. QA type is not in EXCLUDED_QA_TYPES

    Args:
        metadata: Metadata dict from QA bank result
        score: Search score
        threshold: Dynamic threshold for the query
        query: Original query string for CHARACTER count check
        reference_score_offset: Score offset for reference generation (default: 0.02)

    Returns:
        Reference citation string or None
    """
    # aibuddy-ai uses CHARACTER count for reference offset: +0.02 for short queries (<20 chars)
    effective_offset = reference_score_offset if len(query) < 20 else 0.0

    if score < threshold + effective_offset:
        return None

    # Check kb_id != 0
    kb_id = metadata.get("kb_id", "")
    if kb_id == 0 or kb_id == "0":
        return None

    # Check excluded types
    qa_type = metadata.get("types", "")
    if qa_type in EXCLUDED_QA_TYPES:
        return None

    subject_code = metadata.get("subject", "")
    subject_name = SUBJECT_NAME_MAP.get(subject_code.lower(), subject_code)

    if not subject_name:
        return None

    class_id = metadata.get("kb_id", "")
    lesson_raw = metadata.get("lesson", "")

    lesson_number = None
    if isinstance(lesson_raw, str) and lesson_raw.startswith("lesson_"):
        num = lesson_raw.replace("lesson_", "")
        if num != "0":
            lesson_number = num

    publisher = "Nhà xuất bản Giáo dục Việt Nam"

    if lesson_number:
        reference = (
            f'*(Thông tin được tham khảo từ sách "{subject_name}", '
            f"Lớp {class_id}, Bài {lesson_number}, {publisher})*"
        )
    else:
        reference = (
            f'*(Thông tin được tham khảo từ sách "{subject_name}", '
            f"Lớp {class_id}, {publisher})*"
        )

    return reference


def parse_qa_bank_result(tool_result: Any) -> List[Dict[str, Any]]:
    """
    Parse QA bank search result from MCP tool.

    Args:
        tool_result: Raw result from MCP tool call

    Returns:
        List of QA bank results
    """
    qa_results = []

    if tool_result and hasattr(tool_result, 'content'):
        content = tool_result.content
        if isinstance(content, str):
            try:
                qa_results = json.loads(content)
            except json.JSONDecodeError:
                try:
                    qa_results = ast.literal_eval(content)
                except (ValueError, SyntaxError):
                    logger.debug("qa_bank_parse_failed")
        elif isinstance(content, list):
            qa_results = content

    return qa_results


async def search_qa_bank(
    query: str,
    collection: str,
    mcp_client: MCPClientProtocol,
    top_k: int = 3,
    threshold: float = 0.82,
    qa_bank_enabled: bool = True,
) -> QABankResult:
    """
    Search QA bank for matching Q&A pairs.

    This is the core QA bank search logic that can be used by all agents.

    Args:
        query: Search query
        collection: QA bank collection name (e.g., "htlt_qa_bank")
        mcp_client: MCP client for tool calls (must implement MCPClientProtocol)
        top_k: Number of results to return (default: 3)
        threshold: Base similarity threshold (default: 0.82)
        qa_bank_enabled: Whether QA bank is enabled (default: True)

    Returns:
        QABankResult with search results and metadata
    """
    start_time = time.time()

    # Check if QA bank is enabled
    if not qa_bank_enabled:
        logger.debug("qa_bank_disabled")
        return QABankResult(
            qa_bank_results=[],
            qa_bank_score=0.0,
            qa_bank_used=False,
            qa_bank_reference=None,
            latency_qa_bank_ms=0.0,
        )

    if not query:
        logger.debug("qa_bank_no_query")
        return QABankResult(
            qa_bank_results=[],
            qa_bank_score=0.0,
            qa_bank_used=False,
            qa_bank_reference=None,
            latency_qa_bank_ms=0.0,
        )

    if mcp_client is None:
        logger.debug("qa_bank_no_mcp_client")
        return QABankResult(
            qa_bank_results=[],
            qa_bank_score=0.0,
            qa_bank_used=False,
            qa_bank_reference=None,
            latency_qa_bank_ms=0.0,
        )

    try:
        logger.debug("qa_bank_search_start", query=query[:50], collection=collection)

        # Calculate dynamic threshold
        dynamic_thresh = dynamic_threshold_qa_bank(
            query=query,
            base_threshold=threshold,
        )

        # Call QA bank search via MCP
        tool_result = await mcp_client.call_tool("kb_search_qa_bank", {
            "query": query,
            "collection": collection,
            "top_k": top_k,
        })

        # Parse result
        qa_results = parse_qa_bank_result(tool_result)

        logger.debug("qa_bank_results_count", count=len(qa_results))

        if not qa_results:
            qa_time_ms = (time.time() - start_time) * 1000
            return QABankResult(
                qa_bank_results=[],
                qa_bank_score=0.0,
                qa_bank_used=False,
                qa_bank_reference=None,
                latency_qa_bank_ms=qa_time_ms,
            )

        # Get best match score
        best_result = qa_results[0] if qa_results else None
        best_score = best_result.get("score", 0.0) if best_result else 0.0

        logger.debug(
            "qa_bank_best_match",
            best_score=best_score,
            threshold=dynamic_thresh,
        )

        # Check if score meets threshold
        qa_bank_used = best_score >= dynamic_thresh

        # Generate reference if score is high enough
        qa_bank_reference = None
        if qa_bank_used and best_result:
            metadata = best_result.get("metadata", {})
            qa_bank_reference = generate_reference(
                metadata=metadata,
                score=best_score,
                threshold=dynamic_thresh,
                query=query,  # Pass query for CHARACTER count check
            )
            if qa_bank_reference:
                logger.debug("qa_bank_reference_generated")

        qa_time_ms = (time.time() - start_time) * 1000

        logger.debug(
            "qa_bank_search_complete",
            latency_ms=qa_time_ms,
            qa_bank_used=qa_bank_used,
            best_score=best_score,
        )

        return QABankResult(
            qa_bank_results=qa_results,
            qa_bank_score=best_score,
            qa_bank_used=qa_bank_used,
            qa_bank_reference=qa_bank_reference,
            latency_qa_bank_ms=qa_time_ms,
        )

    except Exception as e:
        logger.error("qa_bank_search_error", error=str(e))
        qa_time_ms = (time.time() - start_time) * 1000
        return QABankResult(
            qa_bank_results=[],
            qa_bank_score=0.0,
            qa_bank_used=False,
            qa_bank_reference=None,
            latency_qa_bank_ms=qa_time_ms,
        )


def get_qa_bank_answer(qa_results: List[Dict[str, Any]]) -> Optional[str]:
    """
    Extract answer from QA bank results.

    Args:
        qa_results: List of QA bank search results

    Returns:
        Answer string or None
    """
    if not qa_results:
        return None

    best_result = qa_results[0]
    metadata = best_result.get("metadata", {})

    # Try to get answer from metadata first, then content
    answer = metadata.get("answer", "")
    if not answer:
        answer = best_result.get("content", "")

    return answer if answer else None


def format_qa_bank_response(
    answer: str,
    reference: Optional[str] = None,
) -> str:
    """
    Format QA bank answer with optional reference citation.

    Args:
        answer: The answer text
        reference: Optional reference citation

    Returns:
        Formatted response string
    """
    if reference:
        return f"{answer}\n\n{reference}"
    return answer
