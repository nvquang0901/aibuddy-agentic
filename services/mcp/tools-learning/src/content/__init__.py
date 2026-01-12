"""Content Module for MCP Tools Learning.

Provides tools for fetching educational content:
- Book PDFs (theory/practice)
- Practice data with exercises
- SCORM/digital learning content
"""
from .config import (
    CONTENT_TYPES,
    THEORY_KEYWORDS,
    PRACTICE_KEYWORDS,
    SCORM_PATTERN,
    SCORM_API_URL,
    SCORM_SUBJECT_MAP,
    BOOK_PATTERNS,
    SUBJECT_NAMES,
    PRACTICE_PAGE_NUMBERS,
    VALID_SUBJECTS,
)
from .service import (
    ContentService,
    get_content_service,
    _normalize_vietnamese,
    _is_theory_request,
    _is_practice_request,
    _detect_book,
    _extract_class_lesson,
    _load_th_data,
)
from .tools import (
    fetch_book_pdf,
    fetch_practice_data,
    fetch_scorm_data,
)

__all__ = [
    # Config
    "CONTENT_TYPES",
    "THEORY_KEYWORDS",
    "PRACTICE_KEYWORDS",
    "SCORM_PATTERN",
    "SCORM_API_URL",
    "SCORM_SUBJECT_MAP",
    "BOOK_PATTERNS",
    "SUBJECT_NAMES",
    "PRACTICE_PAGE_NUMBERS",
    "VALID_SUBJECTS",
    # Service
    "ContentService",
    "get_content_service",
    "_normalize_vietnamese",
    "_is_theory_request",
    "_is_practice_request",
    "_detect_book",
    "_extract_class_lesson",
    "_load_th_data",
    # Tools
    "fetch_book_pdf",
    "fetch_practice_data",
    "fetch_scorm_data",
]
