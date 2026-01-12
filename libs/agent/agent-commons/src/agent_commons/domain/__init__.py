"""Domain-Specific Utilities (Education/AI Buddy).

Provides domain-specific functionality:
- QA Bank: search_qa_bank, dynamic_threshold_qa_bank
- Intent: Intent detection for quiz, chitchat, hints
"""

from agent_commons.domain.qa_bank import (
    search_qa_bank,
    dynamic_threshold_qa_bank,
    generate_reference,
    parse_qa_bank_result,
    get_qa_bank_answer,
    format_qa_bank_response,
    QABankResult,
    SUBJECT_NAME_MAP,
    EXCLUDED_QA_TYPES,
)
from agent_commons.domain.intent import (
    Intent,
    detect_intent,
    is_hint_request,
    is_chitchat,
    requires_kb_search,
    get_intent_metadata,
    IntentDetector,
    QUIZ_CREATION_KEYWORDS,
    QUIZ_EVALUATION_KEYWORDS,
    CHITCHAT_KEYWORDS,
    HINT_KEYWORDS,
)

__all__ = [
    # QA Bank
    "search_qa_bank",
    "dynamic_threshold_qa_bank",
    "generate_reference",
    "parse_qa_bank_result",
    "get_qa_bank_answer",
    "format_qa_bank_response",
    "QABankResult",
    "SUBJECT_NAME_MAP",
    "EXCLUDED_QA_TYPES",
    # Intent
    "Intent",
    "detect_intent",
    "is_hint_request",
    "is_chitchat",
    "requires_kb_search",
    "get_intent_metadata",
    "IntentDetector",
    "QUIZ_CREATION_KEYWORDS",
    "QUIZ_EVALUATION_KEYWORDS",
    "CHITCHAT_KEYWORDS",
    "HINT_KEYWORDS",
]
