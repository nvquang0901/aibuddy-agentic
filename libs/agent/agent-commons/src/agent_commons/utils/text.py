"""
Text Processing Utilities for Agent Commons.

Provides text normalization and post-processing utilities.
Migrated from agent-base/nodes/normalize.py and postprocess.py.
"""

import re
import unicodedata
from typing import Optional

from .logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Text Normalization
# =============================================================================

def normalize_text(text: str) -> str:
    """
    Normalize Vietnamese/Unicode text.

    Performs:
    - Unicode NFC normalization
    - Whitespace cleanup
    - Strip leading/trailing whitespace

    Args:
        text: Raw text input

    Returns:
        Normalized text

    Example:
        >>> normalize_text("  Hello   World  ")
        "Hello World"
    """
    if not text:
        return ""

    # Unicode NFC normalization (for Vietnamese)
    text = unicodedata.normalize("NFC", text)

    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def normalize_query(query: str) -> str:
    """
    Normalize a user query for processing.

    Same as normalize_text but with query-specific logging.

    Args:
        query: Raw user query

    Returns:
        Normalized query
    """
    normalized = normalize_text(query)

    if len(query) != len(normalized):
        logger.debug(
            "query_normalized",
            original_length=len(query),
            normalized_length=len(normalized),
        )

    return normalized


def remove_special_chars(text: str, keep_punctuation: bool = True) -> str:
    """
    Remove special characters from text.

    Args:
        text: Input text
        keep_punctuation: If True, keep basic punctuation (.,!?-)

    Returns:
        Cleaned text
    """
    if not text:
        return ""

    if keep_punctuation:
        # Keep letters, numbers, spaces, and basic punctuation
        text = re.sub(r'[^\w\s.,!?\-\'\"():;]', '', text, flags=re.UNICODE)
    else:
        # Keep only letters, numbers, and spaces
        text = re.sub(r'[^\w\s]', '', text, flags=re.UNICODE)

    return normalize_text(text)


# =============================================================================
# Response Post-processing
# =============================================================================

def clean_response(text: str) -> str:
    """
    Clean response text.

    Performs:
    - Remove excessive newlines
    - Trim trailing whitespace from lines
    - Strip overall whitespace

    Args:
        text: Raw response text

    Returns:
        Cleaned text
    """
    if not text:
        return text

    # Remove excessive newlines (more than 2)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove trailing whitespace from lines
    lines = [line.rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)

    # Strip overall
    text = text.strip()

    return text


def format_code_blocks(
    text: str,
    default_language: str = "python",
) -> str:
    """
    Format code blocks for display.

    Ensures code blocks have language hints for syntax highlighting.

    Args:
        text: Text with code blocks
        default_language: Default language for unlabeled code blocks

    Returns:
        Formatted text
    """
    if not text:
        return text

    # Add language hint to bare code blocks
    pattern = r'```\s*\n'
    replacement = f'```{default_language}\n'
    text = re.sub(pattern, replacement, text)

    return text


def truncate_text(
    text: str,
    max_length: int = 2000,
    ellipsis: str = "...",
    break_at_sentence: bool = True,
) -> str:
    """
    Truncate text if too long.

    Args:
        text: Response text
        max_length: Maximum character length
        ellipsis: String to append when truncating
        break_at_sentence: If True, try to break at sentence boundary

    Returns:
        Truncated text (or original if within limit)
    """
    if not text or len(text) <= max_length:
        return text

    truncated = text[:max_length]

    if break_at_sentence:
        # Try to end at sentence boundary
        for punct in ['. ', '! ', '? ', '.\n', '!\n', '?\n']:
            last_pos = truncated.rfind(punct)
            if last_pos > max_length * 0.7:
                return truncated[:last_pos + 1]

    # Fall back to word boundary
    last_space = truncated.rfind(' ')
    if last_space > max_length * 0.8:
        truncated = truncated[:last_space]

    return truncated.rstrip() + ellipsis


def post_process_response(
    response: str,
    max_length: Optional[int] = None,
    format_code: bool = True,
) -> str:
    """
    Full post-processing pipeline for agent responses.

    Performs:
    1. Clean whitespace
    2. Format code blocks (optional)
    3. Truncate if needed (optional)

    Args:
        response: Raw response text
        max_length: Maximum length (None = no truncation)
        format_code: Whether to format code blocks

    Returns:
        Post-processed response
    """
    if not response:
        return response

    # Clean
    processed = clean_response(response)

    # Format code blocks
    if format_code:
        processed = format_code_blocks(processed)

    # Truncate if needed
    if max_length:
        processed = truncate_text(processed, max_length=max_length)

    logger.debug(
        "response_postprocessed",
        original_length=len(response),
        processed_length=len(processed),
    )

    return processed


# =============================================================================
# Markdown Utilities
# =============================================================================

def strip_markdown(text: str) -> str:
    """
    Remove markdown formatting from text.

    Args:
        text: Text with markdown

    Returns:
        Plain text
    """
    if not text:
        return text

    # Remove code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    text = re.sub(r'`[^`]+`', '', text)

    # Remove headers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

    # Remove bold/italic
    text = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', text)
    text = re.sub(r'_{1,2}([^_]+)_{1,2}', r'\1', text)

    # Remove links
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

    # Remove images
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)

    # Remove blockquotes
    text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)

    # Remove horizontal rules
    text = re.sub(r'^[-*_]{3,}$', '', text, flags=re.MULTILINE)

    return clean_response(text)


def extract_code_blocks(text: str) -> list[tuple[str, str]]:
    """
    Extract code blocks from markdown text.

    Args:
        text: Markdown text with code blocks

    Returns:
        List of (language, code) tuples
    """
    if not text:
        return []

    pattern = r'```(\w*)\n([\s\S]*?)```'
    matches = re.findall(pattern, text)

    return [(lang or "text", code.strip()) for lang, code in matches]


# =============================================================================
# Token/Word Utilities
# =============================================================================

def count_words(text: str) -> int:
    """
    Count words in text.

    Args:
        text: Input text

    Returns:
        Word count
    """
    if not text:
        return 0

    return len(text.split())


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """
    Estimate token count for text.

    This is a rough estimation based on character count.
    For accurate counts, use tiktoken or similar.

    Args:
        text: Input text
        chars_per_token: Average characters per token (default 4 for English)

    Returns:
        Estimated token count
    """
    if not text:
        return 0

    return int(len(text) / chars_per_token)


def truncate_to_word_limit(text: str, max_words: int) -> str:
    """
    Truncate text to word limit.

    Args:
        text: Input text
        max_words: Maximum number of words

    Returns:
        Truncated text
    """
    if not text:
        return text

    words = text.split()
    if len(words) <= max_words:
        return text

    return ' '.join(words[:max_words]) + "..."
