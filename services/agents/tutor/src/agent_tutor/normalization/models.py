"""Normalization data models."""

from typing import Optional, List, Literal, Dict, Any
from pydantic import BaseModel, Field


class Entity(BaseModel):
    """Extracted entity from text."""
    text: str
    type: str  # e.g., "PERSON", "LOCATION", "DATE", etc.
    value: Optional[str] = None  # Normalized value
    start: int  # Start position in text
    end: int  # End position in text
    confidence: float = 1.0


class NormalizationMetadata(BaseModel):
    """Metadata about normalization process."""
    processing_time_ms: float = 0.0
    input_length: int = 0
    output_length: int = 0
    warnings: List[str] = Field(default_factory=list)
    blocked: bool = False
    block_reason: Optional[str] = None


class NormalizedQuery(BaseModel):
    """Normalized query result."""

    # Text
    original_text: str
    cleaned_text: str

    # Language detection
    language: str = "vi"
    language_confidence: float = 0.0

    # Intent classification
    intent: str = "unknown"
    intent_confidence: float = 0.0

    # Entity extraction
    entities: List[Entity] = Field(default_factory=list)

    # Metadata
    metadata: NormalizationMetadata = Field(default_factory=NormalizationMetadata)

    def is_blocked(self) -> bool:
        """Check if query was blocked."""
        return self.metadata.blocked

    def get_entities_by_type(self, entity_type: str) -> List[Entity]:
        """Get entities of a specific type."""
        return [e for e in self.entities if e.type == entity_type]


class ValidationResult(BaseModel):
    """Result from security validation."""
    is_safe: bool = True
    detected_patterns: List[str] = Field(default_factory=list)
    severity: Literal["none", "low", "medium", "high"] = "none"
    pattern_types: List[str] = Field(default_factory=list)  # e.g., ["prompt_injection", "sql"]


class LanguageResult(BaseModel):
    """Result from language detection."""
    language_code: str
    confidence: float
    is_supported: bool = True


class IntentResult(BaseModel):
    """Result from intent classification."""
    intent: str
    confidence: float
    secondary_intents: Dict[str, float] = Field(default_factory=dict)
