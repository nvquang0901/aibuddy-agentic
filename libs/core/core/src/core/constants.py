"""
Core Constants for AI Buddy
Subject mappings and common constants used across the system
Ported from aibuddy-ai rag_agent.py
"""
from typing import Dict, FrozenSet

# Subject code to full Vietnamese name mapping (aligned with aibuddy-ai)
# Used for reference generation and display
# SOURCE OF TRUTH - Other files import from here:
#   - libs/agent/agent-commons/src/agent_commons/domain/qa_bank.py → SUBJECT_NAME_MAP
#   - services/orchestrator/src/orchestrator/qa_bank/config.py → QA_BANK_SUBJECT_MAP
#   - services/mcp/tools-learning/src/content/config.py → SUBJECT_NAMES
SUBJECT_MAP: Dict[str, str] = {
    "vhnt": "Giáo dục văn hóa - nghệ thuật",
    "sd": "Sống đẹp theo gương Bác Hồ",
    "sđ": "Sống đẹp theo gương Bác Hồ",  # Vietnamese đ variant
    "htlt": "Hành trình lí tưởng - Tuổi trẻ Việt Nam",
    "ttnt": "Trí tuệ nhân tạo",
    "block": "Lập trình trực quan",
}

# Valid subject codes
VALID_SUBJECTS: FrozenSet[str] = frozenset({
    "ttnt", "vhnt", "htlt", "sd", "block"
})

# QA Bank document types
QA_BANK_TYPES: FrozenSet[str] = frozenset({
    "test_case",
    "extract_from_book",
    "extract_from_book_bonus",
    "bug",
})

# Types that should include reference citations
REFERENCE_TYPES: FrozenSet[str] = frozenset({
    "test_case",
    "extract_from_book",
    "bug",
})

# Types excluded from reference citations (aligned with aibuddy-ai)
NO_REFERENCE_TYPES: FrozenSet[str] = frozenset({
    "extract_from_book_bonus",
    "extract_from_aibuddy",
    "extract_from_block",
    "extract_from_sense",
})

# Default collection names
DEFAULT_QA_BANK_COLLECTION = "qa_bank_collection"
DEFAULT_SUMMARY_COLLECTION = "summary_collection"
DEFAULT_MERGED_COLLECTION = "merged_collection"

# Reference citation threshold offset (aligned with aibuddy-ai)
# When score >= threshold + REFERENCE_SCORE_OFFSET, generate citation
REFERENCE_SCORE_OFFSET: float = 0.02

# Publisher name for citations (aligned with aibuddy-ai)
PUBLISHER_NAME = "Nhà xuất bản Giáo dục Việt Nam"


def get_subject_name(subject_code: str) -> str:
    """
    Get full Vietnamese name for a subject code.

    Args:
        subject_code: Subject code (e.g., "ttnt", "vhnt")

    Returns:
        Full Vietnamese name or the original code if not found
    """
    return SUBJECT_MAP.get(subject_code.lower(), subject_code)


def is_valid_subject(subject_code: str) -> bool:
    """
    Check if a subject code is valid.

    Args:
        subject_code: Subject code to validate

    Returns:
        True if valid, False otherwise
    """
    return subject_code.lower() in VALID_SUBJECTS


def is_reference_type(qa_type: str) -> bool:
    """
    Check if a QA bank type should include reference citations.

    Uses exclusion logic (aligned with aibuddy-ai):
    Returns True unless qa_type is in NO_REFERENCE_TYPES.

    Args:
        qa_type: QA bank document type

    Returns:
        True if reference should be included
    """
    return qa_type not in NO_REFERENCE_TYPES


__all__ = [
    "SUBJECT_MAP",
    "VALID_SUBJECTS",
    "QA_BANK_TYPES",
    "REFERENCE_TYPES",
    "NO_REFERENCE_TYPES",
    "DEFAULT_QA_BANK_COLLECTION",
    "DEFAULT_SUMMARY_COLLECTION",
    "DEFAULT_MERGED_COLLECTION",
    "REFERENCE_SCORE_OFFSET",
    "PUBLISHER_NAME",
    "get_subject_name",
    "is_valid_subject",
    "is_reference_type",
]
