"""QA Bank reference extraction utilities."""

import re
from typing import Any, Dict, Optional

from orchestrator.qa_bank.config import (
    QA_BANK_BASE_THRESHOLD,
    QA_BANK_MIN_THRESHOLD,
    QA_BANK_MAX_THRESHOLD,
    QA_BANK_EXCLUDED_TYPES,
    QA_BANK_SUBJECT_MAP,
)


def is_math_question(text: str) -> bool:
    """Check if text contains math operations (e.g., 1+2, 3*4).

    Args:
        text: Text to check

    Returns:
        True if text contains math operations
    """
    return bool(re.search(r"\d+\s*[\+\-\*/x×÷]\s*\d+", text))


def contains_explicit_grade_or_lesson(text: str) -> bool:
    """Check if text contains explicit lesson reference (e.g., 'bài 5', 'lesson 3').

    Args:
        text: Text to check

    Returns:
        True if text contains explicit lesson reference
    """
    text = text.lower()
    if re.search(r"\b(bài|bai|lesson)\s*(\d{1,3})\b", text):
        return True
    return False


def dynamic_threshold(query: str) -> float:
    """Calculate dynamic threshold based on query length (aibuddy-ai logic).

    - Short queries (<=20 words): base + 0.02 = 0.84
    - Long queries (>20 words): base - 0.02 = 0.80
    - Clamped between min_thresh and max_thresh

    Args:
        query: User query string

    Returns:
        Threshold value between 0.60 and 0.90
    """
    query_len = len(query.split())

    if query_len <= 20:
        adjusted = QA_BANK_BASE_THRESHOLD + 0.02
    else:
        adjusted = QA_BANK_BASE_THRESHOLD - 0.02

    return max(QA_BANK_MIN_THRESHOLD, min(QA_BANK_MAX_THRESHOLD, adjusted))


def extract_reference(qa_result: Dict[str, Any], query: str) -> Optional[str]:
    """Extract reference string from QA Bank metadata (aibuddy-ai logic).

    Only extracts reference if:
    - Score >= threshold + 0.02 (for short queries) or threshold (for long queries)
    - kb_id is not 0
    - types is not in excluded list
    - Query is not a math question
    - Query does not contain explicit grade/lesson reference

    Args:
        qa_result: QA Bank search result with metadata
        query: Original query string

    Returns:
        Reference string or None
    """
    metadata = qa_result.get("metadata", {})
    # aibuddy-ai uses DENSE score for reference threshold check, not hybrid
    score = qa_result.get("dense_score", qa_result.get("score", 0))
    threshold = dynamic_threshold(query)

    # Higher threshold for reference extraction (short queries)
    # aibuddy-ai uses CHARACTER count (len(query)), not word count
    ref_threshold = threshold + 0.02 if len(query) < 20 else threshold

    qa_type = metadata.get("types", "")
    kb_id = metadata.get("kb_id", "")

    # Skip extraction for certain types
    if qa_type in QA_BANK_EXCLUDED_TYPES:
        return None

    # Skip for math questions (aibuddy-ai logic)
    if is_math_question(query.lower()):
        return None

    # Skip if query contains explicit grade/lesson (user already knows the source)
    if contains_explicit_grade_or_lesson(query):
        return None

    # Check conditions
    if score < ref_threshold:
        return None
    if not kb_id or kb_id == 0 or kb_id == "0":
        return None

    # Extract subject name
    subject_raw = metadata.get("subject", "")
    subject_name = QA_BANK_SUBJECT_MAP.get(subject_raw, subject_raw)

    # Extract lesson number
    lesson_raw = metadata.get("lesson", "")
    lesson_number = ""
    if isinstance(lesson_raw, str) and lesson_raw.startswith("lesson_"):
        num = lesson_raw.replace("lesson_", "")
        if num != "0":
            lesson_number = num

    # Build reference string
    if lesson_number:
        return (
            f'*(Thông tin được tham khảo từ sách "{subject_name}", '
            f"Lớp {kb_id}, Bài {lesson_number}, Nhà xuất bản Giáo dục Việt Nam)*"
        )
    else:
        return (
            f'*(Thông tin được tham khảo từ sách "{subject_name}", '
            f"Lớp {kb_id}, Nhà xuất bản Giáo dục Việt Nam)*"
        )
