"""
Vietnamese Text Processing Utilities
Functions for handling Vietnamese text normalization and extraction
Ported from original rag_agent.py
"""
import re
from typing import Optional, Tuple

from .text_utils import safe_encode_decode


def normalize_vietnamese_text(text: str) -> str:
    """
    Chuẩn hóa text tiếng Việt - GIỮ NGUYÊN XUỐNG DÒNG

    Args:
        text: Vietnamese text to normalize

    Returns:
        Normalized text with preserved newlines
    """
    if not text:
        return ""

    text = safe_encode_decode(text)
    # Remove control characters except newline
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    # Collapse multiple spaces/tabs to single space (but keep newlines)
    text = re.sub(r'[ \t]+', ' ', text)

    # Process line by line to strip each line
    lines = text.split('\n')
    lines = [line.strip() for line in lines]
    text = '\n'.join(lines)
    text = text.strip()

    return text


def normalize_query_text(text: str) -> str:
    """
    Chuẩn hóa text cho query (loại bỏ newline)

    Args:
        text: Query text to normalize

    Returns:
        Normalized query text (lowercase, no newlines)
    """
    if not text:
        return ""

    text = safe_encode_decode(text)
    # Remove all control characters including newlines
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
    # Collapse all whitespace to single space
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.lower()
    return text


def extract_grade_from_query(query: str) -> Tuple[Optional[int], str]:
    """
    Nhận dạng lớp học trong query (1–12).
    Trả về (grade, cleaned_query).

    Args:
        query: Query containing grade information

    Returns:
        Tuple of (grade number or None, cleaned query without grade text)
    """
    q = query.lower()

    # --- 1. Dạng số: "lớp 5", "lop5", "l5", "gr 10" ---
    match = re.search(r"(lớp|lop|l|gr)\s*([0-9]{1,2})", q)
    if match:
        grade_num = int(match.group(2))
        if 1 <= grade_num <= 12:
            cleaned = re.sub(r"(lớp|lop|l|gr)\s*[0-9]{1,2}", "", q).strip()
            return grade_num, cleaned

    # --- 2. Dạng chữ ---
    text2num = {
        "một": 1, "mot": 1,
        "hai": 2,
        "ba": 3,
        "bốn": 4, "bon": 4, "tư": 4, "tu": 4,
        "năm": 5, "nam": 5,
        "sáu": 6, "sau": 6,
        "bảy": 7, "bay": 7, "bẩy": 7,
        "tám": 8, "tam": 8,
        "chín": 9, "chin": 9,
        "mười hai": 12, "muoi hai": 12,
        "mười một": 11, "muoi mot": 11,
        "mười": 10, "muoi": 10,
    }
    for word, num in text2num.items():
        if f"lớp {word}" in q or f"lop {word}" in q:
            cleaned = q.replace(f"lớp {word}", "").replace(f"lop {word}", "").strip()
            return num, cleaned

    return None, query


def contains_explicit_grade_or_lesson(text: str) -> bool:
    """
    Check if text contains explicit grade or lesson references.

    Args:
        text: Text to check

    Returns:
        True if text contains grade/lesson reference
    """
    text = text.lower()
    if re.search(r"\b(lớp|lop|class)\s*(1[0-2]|[1-9])\b", text):
        return True
    if re.search(r"\b(bài|bai|lesson)\s*(\d{1,3})\b", text):
        return True

    return False


__all__ = [
    "normalize_vietnamese_text",
    "normalize_query_text",
    "extract_grade_from_query",
    "contains_explicit_grade_or_lesson",
]
