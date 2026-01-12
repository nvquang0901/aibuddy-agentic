"""
Reference Citation Generator for QA Bank
Generates textbook reference citations based on metadata
Ported from aibuddy-ai rag_agent.py:569-592
"""
import re
from typing import Dict, Any, Optional
from dataclasses import dataclass

from .constants import (
    SUBJECT_MAP,
    PUBLISHER_NAME,
    REFERENCE_SCORE_OFFSET,
    is_reference_type,
)


@dataclass
class ReferenceInfo:
    """Information extracted from QA bank metadata for reference generation"""
    subject_code: str
    subject_name: str
    class_id: str
    lesson_number: Optional[str]
    qa_type: str
    score: float


def extract_lesson_number(lesson_raw: str) -> Optional[str]:
    """
    Extract lesson number from lesson field.

    Args:
        lesson_raw: Raw lesson string (e.g., "lesson_5", "lesson_0")

    Returns:
        Lesson number as string, or None if not applicable
    """
    if not isinstance(lesson_raw, str):
        return None

    if lesson_raw.startswith("lesson_"):
        num = lesson_raw.replace("lesson_", "")
        # lesson_0 means no specific lesson
        if num != "0":
            return num

    # Try to extract number from other formats
    match = re.search(r"(\d+)", lesson_raw)
    if match:
        num = match.group(1)
        if num != "0":
            return num

    return None


def extract_reference_info(
    metadata: Dict[str, Any],
    score: float = 0.0
) -> ReferenceInfo:
    """
    Extract reference information from QA bank metadata.

    Args:
        metadata: Metadata dict from QA bank result
        score: Search score

    Returns:
        ReferenceInfo dataclass with extracted information
    """
    subject_code = metadata.get("subject", "")
    subject_name = SUBJECT_MAP.get(subject_code.lower(), subject_code)

    lesson_raw = metadata.get("lesson", "")
    lesson_number = extract_lesson_number(lesson_raw)

    class_id = metadata.get("kb_id", "")
    qa_type = metadata.get("types", "")

    return ReferenceInfo(
        subject_code=subject_code,
        subject_name=subject_name,
        class_id=str(class_id),
        lesson_number=lesson_number,
        qa_type=qa_type,
        score=score
    )


def generate_reference(
    metadata: Dict[str, Any],
    score: float,
    threshold: float
) -> Optional[str]:
    """
    Generate reference citation string if conditions are met.

    Conditions for reference generation:
    1. Score >= threshold + REFERENCE_SCORE_OFFSET (0.04)
    2. QA type is not 'extract_from_book_bonus'

    Args:
        metadata: Metadata dict from QA bank result
        score: Search score
        threshold: Dynamic threshold for the query

    Returns:
        Reference citation string or None
    """
    # Check score threshold
    if score < threshold + REFERENCE_SCORE_OFFSET:
        return None

    info = extract_reference_info(metadata, score)

    # Check if type should have reference
    if not is_reference_type(info.qa_type):
        return None

    # Don't generate if we don't have subject name
    if not info.subject_name:
        return None

    # Generate reference string
    if info.lesson_number:
        reference = (
            f'*(Thông tin được tham khảo từ sách "{info.subject_name}", '
            f"Lớp {info.class_id}, Bài {info.lesson_number}, {PUBLISHER_NAME})*"
        )
    else:
        reference = (
            f'*(Thông tin được tham khảo từ sách "{info.subject_name}", '
            f"Lớp {info.class_id}, {PUBLISHER_NAME})*"
        )

    return reference


def should_generate_reference(
    metadata: Dict[str, Any],
    score: float,
    threshold: float,
    query: str
) -> bool:
    """
    Check if a reference should be generated for this result.

    Additional checks:
    - Query should not contain explicit grade/lesson references
    - Query should not be a math question

    Args:
        metadata: Metadata dict from QA bank result
        score: Search score
        threshold: Dynamic threshold for the query
        query: Original user query

    Returns:
        True if reference should be generated
    """
    # Import here to avoid circular imports
    from .vietnamese import contains_explicit_grade_or_lesson
    from .text_utils import is_math_question

    # Check score threshold
    if score < threshold + REFERENCE_SCORE_OFFSET:
        return False

    qa_type = metadata.get("types", "")

    # Check type exclusions
    if not is_reference_type(qa_type):
        return False

    # Check query conditions
    query_lower = query.lower()
    if contains_explicit_grade_or_lesson(query):
        return False

    if is_math_question(query_lower):
        return False

    return True


def format_reference_with_context(
    reference: str,
    response: str,
    position: str = "end"
) -> str:
    """
    Format response with reference citation.

    Args:
        reference: Reference citation string
        response: Agent response text
        position: Where to place reference ("end" or "start")

    Returns:
        Formatted response with reference
    """
    if not reference:
        return response

    response = response.strip()

    if position == "start":
        return f"{reference}\n\n{response}"
    else:
        return f"{response}\n\n{reference}"


__all__ = [
    "ReferenceInfo",
    "extract_lesson_number",
    "extract_reference_info",
    "generate_reference",
    "should_generate_reference",
    "format_reference_with_context",
]
