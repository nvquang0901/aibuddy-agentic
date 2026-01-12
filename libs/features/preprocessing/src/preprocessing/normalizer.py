"""
Input Normalizer
Normalizes user input for consistent processing
"""
import re
import unicodedata
from typing import Optional


class InputNormalizer:
    """
    Stateless input normalizer for preprocessing.

    Handles:
    - Whitespace normalization
    - Unicode normalization
    - Empty/None input
    """

    def normalize(self, text: Optional[str]) -> str:
        """
        Normalize input text.

        Args:
            text: Input text (may be None or empty)

        Returns:
            Normalized text (empty string if input is None/empty)
        """
        # Handle None/empty
        if not text:
            return ""

        # Unicode normalization (NFKC - compatibility decomposition + canonical composition)
        text = unicodedata.normalize("NFKC", text)

        # Strip leading/trailing whitespace
        text = text.strip()

        # Normalize internal whitespace (multiple spaces/newlines -> single space)
        text = re.sub(r'\s+', ' ', text)

        return text

    def normalize_for_search(self, text: Optional[str]) -> str:
        """
        Normalize text specifically for KB search.

        Additional processing for better search results.

        Args:
            text: Input text

        Returns:
            Search-optimized normalized text
        """
        text = self.normalize(text)

        if not text:
            return ""

        # Remove common filler words that don't help search
        # Keep Vietnamese question words as they're important
        filler_words = [
            "uh", "um", "hmm", "well",
            "please", "thanks", "thank you",
            "can you", "could you", "would you",
        ]

        text_lower = text.lower()
        for filler in filler_words:
            text_lower = text_lower.replace(filler, " ")

        # Re-normalize whitespace after removals
        text_lower = re.sub(r'\s+', ' ', text_lower).strip()

        # If we removed everything, return original normalized text
        if not text_lower:
            return self.normalize(text)

        return text_lower


# Singleton instance
_normalizer: Optional[InputNormalizer] = None


def get_normalizer() -> InputNormalizer:
    """Get or create normalizer instance."""
    global _normalizer
    if _normalizer is None:
        _normalizer = InputNormalizer()
    return _normalizer


def normalize_input(text: Optional[str]) -> str:
    """Convenience function for normalizing input."""
    return get_normalizer().normalize(text)


def reset_normalizer() -> None:
    """Reset the global normalizer for test isolation."""
    global _normalizer
    _normalizer = None
