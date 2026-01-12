"""Core utilities and common models for AI Buddy."""

__version__ = "0.1.0"

from core.config import BaseConfig, get_settings
from core.models import BaseModel
from core.logging import setup_logging, get_logger

# Text utilities
from core.text_utils import (
    safe_encode_decode,
    normalize_for_fuzzy,
    normalize_for_regex,
    is_valid_query,
    is_math_question,
    preprocess_math,
)

# Vietnamese text processing
from core.vietnamese import (
    normalize_vietnamese_text,
    normalize_query_text,
    extract_grade_from_query,
    contains_explicit_grade_or_lesson,
)

# Fuzzy matching
from core.fuzzy_matching import (
    get_match_score,
    calculate_similarity,
    RAPIDFUZZ_AVAILABLE,
)

# Progress tracking
from core.progress import (
    update_progress,
    get_progress_summary,
    is_interaction_completed,
)

# Constants
from core.constants import (
    SUBJECT_MAP,
    VALID_SUBJECTS,
    QA_BANK_TYPES,
    REFERENCE_TYPES,
    NO_REFERENCE_TYPES,
    DEFAULT_QA_BANK_COLLECTION,
    DEFAULT_SUMMARY_COLLECTION,
    DEFAULT_MERGED_COLLECTION,
    REFERENCE_SCORE_OFFSET,
    PUBLISHER_NAME,
    get_subject_name,
    is_valid_subject,
    is_reference_type,
)

# Reference generation
from core.reference import (
    ReferenceInfo,
    extract_lesson_number,
    extract_reference_info,
    generate_reference,
    should_generate_reference,
    format_reference_with_context,
)

# Conversation history (Options A & C)
from core.conversation_history import (
    HistoryConfig,
    DEFAULT_CONFIG as DEFAULT_HISTORY_CONFIG,
    truncate_history,
    estimate_tokens,
    truncate_by_tokens,
    HistoryStore,
    RedisHistoryStore,
    InMemoryHistoryStore,
    get_history_store,
    set_history_store,
    format_history_for_llm,
    merge_histories,
    create_message,
    create_user_message,
    create_assistant_message,
)

# History middleware (Option C - Redis shared history)
from core.history_middleware import (
    HistoryMiddleware,
    get_history_middleware,
    with_history,
    load_history,
    save_exchange,
)

__all__ = [
    "__version__",
    # Config
    "BaseConfig",
    "get_settings",
    # Models
    "BaseModel",
    # Logging
    "setup_logging",
    "get_logger",
    # Text utilities
    "safe_encode_decode",
    "normalize_for_fuzzy",
    "normalize_for_regex",
    "is_valid_query",
    "is_math_question",
    "preprocess_math",
    # Vietnamese
    "normalize_vietnamese_text",
    "normalize_query_text",
    "extract_grade_from_query",
    "contains_explicit_grade_or_lesson",
    # Fuzzy matching
    "get_match_score",
    "calculate_similarity",
    "RAPIDFUZZ_AVAILABLE",
    # Progress
    "update_progress",
    "get_progress_summary",
    "is_interaction_completed",
    # Constants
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
    # Reference generation
    "ReferenceInfo",
    "extract_lesson_number",
    "extract_reference_info",
    "generate_reference",
    "should_generate_reference",
    "format_reference_with_context",
    # Conversation history
    "HistoryConfig",
    "DEFAULT_HISTORY_CONFIG",
    "truncate_history",
    "estimate_tokens",
    "truncate_by_tokens",
    "HistoryStore",
    "RedisHistoryStore",
    "InMemoryHistoryStore",
    "get_history_store",
    "set_history_store",
    "format_history_for_llm",
    "merge_histories",
    "create_message",
    "create_user_message",
    "create_assistant_message",
    # History middleware (Option C)
    "HistoryMiddleware",
    "get_history_middleware",
    "with_history",
    "load_history",
    "save_exchange",
]
