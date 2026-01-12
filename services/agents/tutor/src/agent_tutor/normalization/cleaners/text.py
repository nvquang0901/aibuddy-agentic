"""Text cleaning utilities."""

import re
import unicodedata
from typing import Optional

from agent_tutor.normalization.config import NormalizationConfig


class TextCleaner:
    """Clean and normalize text input."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        """Initialize cleaner.

        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizationConfig()

        # Compile regex patterns
        self._whitespace_pattern = re.compile(r'\s+')
        self._control_char_pattern = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')

    def clean(self, text: str) -> str:
        """Clean and normalize text.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        result = text

        # 1. Trim whitespace
        result = result.strip()

        # 2. Unicode normalization (NFKC)
        if self.config.normalize_unicode:
            result = unicodedata.normalize('NFKC', result)

        # 3. Remove control characters
        result = self._control_char_pattern.sub('', result)

        # 4. Normalize whitespace
        if self.config.remove_extra_whitespace:
            result = self._whitespace_pattern.sub(' ', result)

        # 5. Optional lowercase
        if self.config.normalize_case:
            result = result.lower()

        # 6. Final trim
        result = result.strip()

        return result

    def truncate(self, text: str, max_length: Optional[int] = None) -> str:
        """Truncate text to max length.

        Args:
            text: Input text
            max_length: Maximum length (uses config if None)

        Returns:
            Truncated text
        """
        max_len = max_length or self.config.max_input_length
        if len(text) <= max_len:
            return text
        return text[:max_len]

    def clean_and_truncate(self, text: str) -> str:
        """Clean and truncate text.

        Args:
            text: Input text

        Returns:
            Cleaned and truncated text
        """
        return self.truncate(self.clean(text))
