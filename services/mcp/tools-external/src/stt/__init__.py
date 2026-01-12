"""
STT (Speech-to-Text) Package
"""
from .silence_detector import (
    calculate_rms,
    is_speech,
    analyze_audio_energy,
    get_speech_segments
)
from .service import (
    STTService,
    get_stt_service
)

__all__ = [
    # Silence detection
    "calculate_rms",
    "is_speech",
    "analyze_audio_energy",
    "get_speech_segments",

    # Service
    "STTService",
    "get_stt_service",
]
