"""Token counting utilities."""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# Try to import tiktoken for accurate counting
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger.warning("tiktoken not available, using estimate-based counting")


class TokenCounter:
    """Count tokens in text."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        """Initialize counter.

        Args:
            model_name: Model name for tiktoken encoding
        """
        self.model_name = model_name
        self._encoding = None

        if TIKTOKEN_AVAILABLE:
            try:
                self._encoding = tiktoken.encoding_for_model(model_name)
            except KeyError:
                # Fallback to cl100k_base for unknown models
                self._encoding = tiktoken.get_encoding("cl100k_base")

    def count(self, text: str) -> int:
        """Count tokens in text.

        Args:
            text: Text to count

        Returns:
            Token count
        """
        if not text:
            return 0

        if self._encoding:
            return len(self._encoding.encode(text))

        # Fallback: estimate based on character count
        # Average 4 characters per token for English
        return int(len(text) / 4)

    def count_messages(self, messages: List[dict]) -> int:
        """Count tokens in a list of messages.

        Args:
            messages: List of message dicts with 'content' key

        Returns:
            Total token count
        """
        total = 0
        for msg in messages:
            content = msg.get("content", "")
            # Add overhead for message formatting (role, etc.)
            total += self.count(content) + 4  # ~4 tokens overhead per message
        return total

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within token limit.

        Args:
            text: Text to truncate
            max_tokens: Maximum tokens

        Returns:
            Truncated text
        """
        if self.count(text) <= max_tokens:
            return text

        if self._encoding:
            tokens = self._encoding.encode(text)
            truncated_tokens = tokens[:max_tokens]
            return self._encoding.decode(truncated_tokens)

        # Fallback: estimate truncation point
        char_limit = max_tokens * 4
        return text[:char_limit]

    def estimate_tokens(self, char_count: int) -> int:
        """Estimate tokens from character count.

        Args:
            char_count: Number of characters

        Returns:
            Estimated token count
        """
        return int(char_count / 4)
