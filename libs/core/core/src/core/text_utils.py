"""
Core Text Utilities
Basic text normalization and validation functions
Ported from original chatUtil.py and rag_agent.py
"""
import re
from typing import Union

from unidecode import unidecode


def safe_encode_decode(text: Union[str, bytes]) -> str:
    """
    Xử lý encoding/decoding an toàn cho tiếng Việt

    Args:
        text: Input text as string or bytes

    Returns:
        Cleaned UTF-8 string
    """
    if isinstance(text, bytes):
        # Decode bytes với error handling
        return text.decode('utf-8', errors='replace')
    elif isinstance(text, str):
        # Encode và decode lại để loại bỏ surrogate characters
        try:
            # Loại bỏ surrogate characters
            cleaned = text.encode('utf-8', errors='ignore').decode('utf-8')
            return cleaned
        except (UnicodeEncodeError, UnicodeDecodeError):
            # Fallback: chỉ giữ lại ASCII characters
            return ''.join(c for c in text if ord(c) < 128)
    return str(text)


def normalize_for_fuzzy(text: str) -> str:
    """
    Gently normalizes a string for fuzzy matching by lowercasing, handling quotes,
    and collapsing multiple spaces into one, while PRESERVING spaces between words.

    Args:
        text: Input text to normalize

    Returns:
        Normalized text suitable for fuzzy matching
    """
    text = unidecode(text)
    replacements = {
        '[x]': '', '"': '', '"': '', ''': '', ''': '', '\"': '', '\'': '', '`': '',
        '.': '', '?': '', '!': '', ',': '', ':': '', ';': '',
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    # Collapse multiple spaces into a single space, but keep them
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()


def normalize_for_regex(text: str) -> str:
    """
    Normalizes a string for robust regex matching by removing ALL whitespace,
    common punctuation, and handling quotes and casing.

    Args:
        text: Input text to normalize

    Returns:
        Normalized text with no whitespace, suitable for regex matching
    """
    text = unidecode(text)
    # Add common punctuation to the list of characters to be removed.
    replacements = {
        '"': '', '"': '', ''': '', ''': '', '\"': '', '\'': '', '`': '',
        '.': '', '?': '', '!': '', ',': '', ':': '', ';': '',
    }

    for old, new in replacements.items():
        text = text.replace(old, new)
    # Remove all whitespace characters
    text = re.sub(r'\s+', '', text)
    return text.lower().strip()


def is_valid_query(query: str) -> bool:
    """
    Kiểm tra xem câu hỏi có phải là một câu hỏi hợp lệ không.

    Args:
        query: Query string to validate

    Returns:
        True if query is valid, False otherwise
    """
    # Loại bỏ các ký tự đặc biệt không mong muốn
    allowed_chars = r'a-zA-Z0-9\sÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ+\-*/='
    normalized = re.sub(f'[^{allowed_chars}]', '', query).strip()

    # Allow arithmetic expressions: must have at least 2 numbers
    numbers = re.findall(r'\d+', normalized)
    if len(numbers) >= 2:
        return True

    # Kiểm tra độ dài và số từ
    if len(set(normalized)) < 3:
        return False

    return True


def is_math_question(text: str) -> bool:
    """
    Detects if text contains arithmetic expressions.

    Args:
        text: Text to check

    Returns:
        True if text contains arithmetic expressions
    """
    return bool(re.search(r"\d+\s*[\+\-\*/x×÷]\s*\d+", text))


def preprocess_math(query: str) -> str:
    """
    Insert spaces around arithmetic operators for better parsing.

    Args:
        query: Math query to preprocess

    Returns:
        Query with spaces around operators
    """
    query = re.sub(r'(\d)([+\-*/=])', r'\1 \2', query)
    query = re.sub(r'([+\-*/=])(\d)', r'\1 \2', query)
    return query


__all__ = [
    "safe_encode_decode",
    "normalize_for_fuzzy",
    "normalize_for_regex",
    "is_valid_query",
    "is_math_question",
    "preprocess_math",
]
