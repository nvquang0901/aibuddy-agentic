"""
Preprocessing Package
Preprocessing pipeline for AI Buddy agents
"""

from preprocessing.models import (
    IntentResult,
    KBPrefetchResult,
    PreprocessedState,
    Intent,
)

from preprocessing.normalizer import (
    InputNormalizer,
    get_normalizer,
    normalize_input,
)

from preprocessing.intent import (
    QUIZ_CREATION_KEYWORDS,
    QUIZ_EVALUATION_KEYWORDS,
    CHITCHAT_KEYWORDS,
    HINT_KEYWORDS,
    KeywordIntentDetector,
    HybridIntentDetector,
)

from preprocessing.kb import (
    KBPrefetcher,
    format_search_results,
    format_single_result,
)

from preprocessing.context import ContextComposer

from preprocessing.pipeline import PreprocessingPipeline

__all__ = [
    # Models
    "IntentResult",
    "KBPrefetchResult",
    "PreprocessedState",
    "Intent",
    # Normalizer
    "InputNormalizer",
    "get_normalizer",
    "normalize_input",
    # Intent Detection
    "QUIZ_CREATION_KEYWORDS",
    "QUIZ_EVALUATION_KEYWORDS",
    "CHITCHAT_KEYWORDS",
    "HINT_KEYWORDS",
    "KeywordIntentDetector",
    "HybridIntentDetector",
    # KB
    "KBPrefetcher",
    "format_search_results",
    "format_single_result",
    # Context
    "ContextComposer",
    # Pipeline
    "PreprocessingPipeline",
]

__version__ = "0.1.0"
