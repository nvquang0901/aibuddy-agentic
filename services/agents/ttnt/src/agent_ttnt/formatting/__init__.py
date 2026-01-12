"""Formatting utilities for TTNT agent."""

from agent_ttnt.formatting.code_blocks import (
    CODE_LANGUAGES,
    detect_language,
    format_code_blocks_smart,
)
from agent_ttnt.formatting.math_notation import format_math_notation

__all__ = [
    "CODE_LANGUAGES",
    "detect_language",
    "format_code_blocks_smart",
    "format_math_notation",
]
