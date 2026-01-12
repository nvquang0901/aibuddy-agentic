"""
TTS (Text-to-Speech) Package
"""
from .preprocessor import (
    VietnamesePreprocessor,
    get_preprocessor,
    preprocess_text,
    LETTER_MAP,
    GREEK_LETTERS,
    SYMBOL_REPLACEMENTS,
    ACRONYM_EXCEPTIONS
)
from .cache import (
    ResponseCache,
    get_response_cache
)
from .service import (
    TTSService,
    get_tts_service,
    SUPPORTED_VOICES
)

__all__ = [
    # Preprocessor
    "VietnamesePreprocessor",
    "get_preprocessor",
    "preprocess_text",
    "LETTER_MAP",
    "GREEK_LETTERS",
    "SYMBOL_REPLACEMENTS",
    "ACRONYM_EXCEPTIONS",

    # Cache
    "ResponseCache",
    "get_response_cache",

    # Service
    "TTSService",
    "get_tts_service",
    "SUPPORTED_VOICES",
]
