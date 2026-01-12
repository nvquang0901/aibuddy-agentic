"""
MCP Tools External Package
TTS and STT services
"""
from .config import (
    TTSConfig,
    STTConfig,
    get_tts_config,
    get_stt_config
)
from .tts import (
    TTSService,
    get_tts_service,
    preprocess_text,
    SUPPORTED_VOICES,
    ResponseCache,
    get_response_cache
)
from .stt import (
    STTService,
    get_stt_service,
    is_speech,
    calculate_rms
)
from .tools import (
    create_external_tools,
    get_tool_definitions
)
# Note: 'app' import removed due to circular import issue
# Use 'from src.server import app' directly where needed

__all__ = [
    # Config
    "TTSConfig",
    "STTConfig",
    "get_tts_config",
    "get_stt_config",

    # TTS
    "TTSService",
    "get_tts_service",
    "preprocess_text",
    "SUPPORTED_VOICES",
    "ResponseCache",
    "get_response_cache",

    # STT
    "STTService",
    "get_stt_service",
    "is_speech",
    "calculate_rms",

    # Tools
    "create_external_tools",
    "get_tool_definitions",
]
