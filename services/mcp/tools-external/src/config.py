"""
Configuration for MCP Tools External
TTS and STT settings
"""
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TTSConfig(BaseSettings):
    """Configuration for Text-to-Speech service"""

    # OpenAI settings
    openai_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("OPENAI_API_KEY", "openai_api_key")
    )

    # Model settings
    model: str = Field(
        default="gpt-4o-mini-tts",
        validation_alias=AliasChoices("TTS_MODEL", "tts_model")
    )

    # Voice settings
    default_voice: str = Field(
        default="alloy",
        validation_alias=AliasChoices("TTS_DEFAULT_VOICE", "tts_default_voice")
    )

    default_instructions: str = Field(
        default="Speak clearly in Vietnamese with a friendly, educational tone.",
        validation_alias=AliasChoices("TTS_DEFAULT_INSTRUCTIONS", "tts_default_instructions")
    )

    # Cache settings
    cache_path: str = Field(
        default="/app/config/ai_response.json",
        validation_alias=AliasChoices("TTS_CACHE_PATH", "tts_cache_path")
    )

    enable_cache: bool = Field(
        default=True,
        validation_alias=AliasChoices("TTS_ENABLE_CACHE", "tts_enable_cache")
    )

    cache_ttl: int = Field(
        default=86400,  # 24 hours
        validation_alias=AliasChoices("TTS_CACHE_TTL", "tts_cache_ttl"),
        description="Cache TTL in seconds"
    )

    redis_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("REDIS_URL", "redis_url"),
        description="Redis URL for caching (if None, uses file-based cache)"
    )

    # Output settings
    temp_dir: str = Field(
        default="/tmp/tts",
        validation_alias=AliasChoices("TTS_TEMP_DIR", "tts_temp_dir")
    )

    audio_format: str = Field(
        default="mp3",
        validation_alias=AliasChoices("TTS_AUDIO_FORMAT", "tts_audio_format")
    )

    # Cleanup settings
    temp_file_max_age: int = Field(
        default=3600,
        validation_alias=AliasChoices("TTS_TEMP_FILE_MAX_AGE", "tts_temp_file_max_age"),
        description="Max age of temp files in seconds before cleanup"
    )

    cleanup_interval: int = Field(
        default=900,
        validation_alias=AliasChoices("TTS_CLEANUP_INTERVAL", "tts_cleanup_interval"),
        description="Cleanup interval in seconds (default: 15 minutes)"
    )

    # Performance settings
    timeout: float = Field(
        default=30.0,
        description="API timeout in seconds"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class STTConfig(BaseSettings):
    """Configuration for Speech-to-Text service"""

    # OpenAI settings
    openai_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("OPENAI_API_KEY", "openai_api_key")
    )

    # Model settings
    model: str = Field(
        default="whisper-1",
        validation_alias=AliasChoices("STT_MODEL", "stt_model")
    )

    # Silence detection
    silence_ratio: float = Field(
        default=0.005,
        validation_alias=AliasChoices("STT_SILENCE_RATIO", "stt_silence_ratio"),
        description="RMS threshold for silence detection"
    )

    min_speech_duration: float = Field(
        default=0.4,
        validation_alias=AliasChoices("STT_MIN_DURATION", "stt_min_duration"),
        description="Minimum speech duration in seconds"
    )

    # Output settings
    temp_dir: str = Field(
        default="/tmp/stt",
        validation_alias=AliasChoices("STT_TEMP_DIR", "stt_temp_dir")
    )

    # Audio settings
    audio_sample_rate: int = Field(
        default=16000,
        validation_alias=AliasChoices("STT_AUDIO_SAMPLE_RATE", "stt_audio_sample_rate"),
        description="Audio sample rate in Hz for conversion"
    )

    # Performance settings
    timeout: float = Field(
        default=30.0,
        description="API timeout in seconds"
    )

    # Language settings
    default_language: str = Field(
        default="vi",
        validation_alias=AliasChoices("STT_DEFAULT_LANGUAGE", "stt_default_language")
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global config instances
_tts_config: Optional[TTSConfig] = None
_stt_config: Optional[STTConfig] = None


def get_tts_config() -> TTSConfig:
    """Get or create global TTS config instance"""
    global _tts_config
    if _tts_config is None:
        _tts_config = TTSConfig()
    return _tts_config


def get_stt_config() -> STTConfig:
    """Get or create global STT config instance"""
    global _stt_config
    if _stt_config is None:
        _stt_config = STTConfig()
    return _stt_config
