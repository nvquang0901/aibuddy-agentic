"""Entity extraction."""

import re
import logging
from typing import List, Optional

from agent_tutor.normalization.models import Entity
from agent_tutor.normalization.config import NormalizationConfig

logger = logging.getLogger(__name__)


# Regex patterns for common entities
ENTITY_PATTERNS = {
    "EMAIL": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    "URL": r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[^\s]*',
    "PHONE": r'(?:\+84|0)(?:\s*\d){9,10}',
    "DATE": r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
    "TIME": r'\b(?:\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:AM|PM|am|pm))?)\b',
    "NUMBER": r'\b\d+(?:[.,]\d+)?\b',
    "MONEY": r'\b(?:\d+(?:[.,]\d+)?)\s*(?:đ|VND|USD|\$|€)\b',
}


class EntityExtractor:
    """Extract entities from text."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        """Initialize extractor.

        Args:
            config: Normalization configuration
        """
        self.config = config or NormalizationConfig()

        # Compile patterns
        self._patterns = {
            entity_type: re.compile(pattern, re.IGNORECASE | re.UNICODE)
            for entity_type, pattern in ENTITY_PATTERNS.items()
            if entity_type in self.config.entity_types or not self.config.entity_types
        }

    def extract(self, text: str) -> List[Entity]:
        """Extract entities from text.

        Args:
            text: Input text

        Returns:
            List of extracted entities
        """
        if not self.config.enable_entity_extraction or not text:
            return []

        entities = []
        seen_spans = set()

        # Extract using regex patterns
        for entity_type, pattern in self._patterns.items():
            for match in pattern.finditer(text):
                span = (match.start(), match.end())

                # Skip overlapping entities
                if any(self._overlaps(span, s) for s in seen_spans):
                    continue

                seen_spans.add(span)
                entities.append(Entity(
                    text=match.group(),
                    type=entity_type,
                    value=self._normalize_value(entity_type, match.group()),
                    start=match.start(),
                    end=match.end(),
                ))

        # Sort by position
        entities.sort(key=lambda e: e.start)

        return entities

    def _overlaps(self, span1: tuple, span2: tuple) -> bool:
        """Check if two spans overlap."""
        return span1[0] < span2[1] and span2[0] < span1[1]

    def _normalize_value(self, entity_type: str, text: str) -> str:
        """Normalize entity value.

        Args:
            entity_type: Type of entity
            text: Raw entity text

        Returns:
            Normalized value
        """
        if entity_type == "PHONE":
            # Remove spaces and format
            return re.sub(r'\s+', '', text)

        if entity_type == "NUMBER":
            # Normalize decimal separator
            return text.replace(',', '.')

        if entity_type == "EMAIL":
            return text.lower()

        return text

    def extract_by_type(self, text: str, entity_type: str) -> List[Entity]:
        """Extract entities of a specific type.

        Args:
            text: Input text
            entity_type: Type to extract

        Returns:
            List of entities of that type
        """
        all_entities = self.extract(text)
        return [e for e in all_entities if e.type == entity_type]
