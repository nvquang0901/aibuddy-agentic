"""Normalization configuration."""

from typing import List
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class NormalizationConfig(BaseSettings):
    """Configuration for normalization pipeline."""

    # Input limits
    max_input_length: int = Field(
        default=4096,
        validation_alias=AliasChoices("NORM_MAX_INPUT_LENGTH", "norm_max_input_length"),
    )

    # Text cleaning
    normalize_case: bool = Field(
        default=False,  # Don't lowercase by default
        validation_alias=AliasChoices("NORM_NORMALIZE_CASE", "norm_normalize_case"),
    )
    remove_extra_whitespace: bool = Field(
        default=True,
        validation_alias=AliasChoices("NORM_REMOVE_EXTRA_WHITESPACE", "norm_remove_extra_whitespace"),
    )
    normalize_unicode: bool = Field(
        default=True,
        validation_alias=AliasChoices("NORM_NORMALIZE_UNICODE", "norm_normalize_unicode"),
    )

    # Language detection
    supported_languages: List[str] = Field(
        default=["vi", "en"],
        validation_alias=AliasChoices("NORM_SUPPORTED_LANGUAGES", "norm_supported_languages"),
    )
    fallback_language: str = Field(
        default="vi",
        validation_alias=AliasChoices("NORM_FALLBACK_LANGUAGE", "norm_fallback_language"),
    )
    language_confidence_threshold: float = Field(
        default=0.7,
        validation_alias=AliasChoices("NORM_LANGUAGE_CONFIDENCE_THRESHOLD", "norm_language_confidence_threshold"),
    )

    # Intent classification
    intent_confidence_threshold: float = Field(
        default=0.6,
        validation_alias=AliasChoices("NORM_INTENT_CONFIDENCE_THRESHOLD", "norm_intent_confidence_threshold"),
    )

    # Security
    enable_injection_detection: bool = Field(
        default=True,
        validation_alias=AliasChoices("NORM_ENABLE_INJECTION_DETECTION", "norm_enable_injection_detection"),
    )
    block_on_injection: bool = Field(
        default=True,
        validation_alias=AliasChoices("NORM_BLOCK_ON_INJECTION", "norm_block_on_injection"),
    )
    log_suspicious_inputs: bool = Field(
        default=True,
        validation_alias=AliasChoices("NORM_LOG_SUSPICIOUS_INPUTS", "norm_log_suspicious_inputs"),
    )

    # Entity extraction
    enable_entity_extraction: bool = Field(
        default=True,
        validation_alias=AliasChoices("NORM_ENABLE_ENTITY_EXTRACTION", "norm_enable_entity_extraction"),
    )
    entity_types: List[str] = Field(
        default=["PERSON", "LOCATION", "ORGANIZATION", "DATE", "TIME", "NUMBER"],
        validation_alias=AliasChoices("NORM_ENTITY_TYPES", "norm_entity_types"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
