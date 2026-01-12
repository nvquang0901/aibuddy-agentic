"""Normalization module for input processing."""

from agent_tutor.normalization.config import NormalizationConfig
from agent_tutor.normalization.models import (
    Entity,
    NormalizationMetadata,
    NormalizedQuery,
    ValidationResult,
    LanguageResult,
    IntentResult,
)
from agent_tutor.normalization.cleaners import TextCleaner, SecurityValidator
from agent_tutor.normalization.detectors import LanguageDetector, IntentClassifier
from agent_tutor.normalization.extractors import EntityExtractor
from agent_tutor.normalization.pipeline import NormalizationPipeline

__all__ = [
    # Config
    "NormalizationConfig",
    # Models
    "Entity",
    "NormalizationMetadata",
    "NormalizedQuery",
    "ValidationResult",
    "LanguageResult",
    "IntentResult",
    # Cleaners
    "TextCleaner",
    "SecurityValidator",
    # Detectors
    "LanguageDetector",
    "IntentClassifier",
    # Extractors
    "EntityExtractor",
    # Pipeline
    "NormalizationPipeline",
]
