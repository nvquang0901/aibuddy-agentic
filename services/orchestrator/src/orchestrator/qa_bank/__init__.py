"""QA Bank search module."""

from orchestrator.qa_bank.config import (
    QA_BANK_ENABLED,
    QA_BANK_BASE_THRESHOLD,
    QA_BANK_MIN_THRESHOLD,
    QA_BANK_MAX_THRESHOLD,
    QA_BANK_COLLECTION,
    QA_BANK_EXCLUDED_TYPES,
    QA_BANK_SUBJECT_MAP,
)
from orchestrator.qa_bank.reference import (
    is_math_question,
    contains_explicit_grade_or_lesson,
    dynamic_threshold,
    extract_reference,
)
from orchestrator.qa_bank.search import QABankSearcher, search_qa_bank
from orchestrator.qa_bank.protocols import IQABankSearcher

__all__ = [
    # Config
    "QA_BANK_ENABLED",
    "QA_BANK_BASE_THRESHOLD",
    "QA_BANK_MIN_THRESHOLD",
    "QA_BANK_MAX_THRESHOLD",
    "QA_BANK_COLLECTION",
    "QA_BANK_EXCLUDED_TYPES",
    "QA_BANK_SUBJECT_MAP",
    # Reference utilities
    "is_math_question",
    "contains_explicit_grade_or_lesson",
    "dynamic_threshold",
    "extract_reference",
    # Search
    "QABankSearcher",
    "search_qa_bank",
    "IQABankSearcher",
]
