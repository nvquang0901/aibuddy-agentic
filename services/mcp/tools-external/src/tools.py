"""
MCP Tools Registration for TTS/STT/PDF/LMS

Note: All tools are exposed via FastAPI endpoints in main.py.
This module provides tool definitions for documentation/discovery.
"""
from typing import List, Dict, Any
import structlog

from .tts import preprocess_text, SUPPORTED_VOICES

logger = structlog.get_logger(__name__)


def create_external_tools():
    """
    Initialize external tools.

    Note: All tools are now exposed via FastAPI endpoints in main.py.
    This function is kept for backwards compatibility and logging.
    """
    logger.info("external_tools_available_via_fastapi", tools=[
        "tts_generate",
        "stt_transcribe",
        "tts_list_voices",
        "tts_preprocess",
        "get_pdf_book",
        "lms_get_scorm_url",
        "minio_exists",
        "get_practice_data"
    ])


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Get tool definitions for registration"""
    return [
        {
            "name": "tts_generate",
            "description": "Generate speech from text using OpenAI TTS",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to convert to speech"
                    },
                    "voice": {
                        "type": "string",
                        "description": "Voice to use",
                        "enum": SUPPORTED_VOICES,
                        "default": "alloy"
                    },
                    "use_cache": {
                        "type": "boolean",
                        "description": "Check cache first",
                        "default": True
                    },
                    "instructions": {
                        "type": "string",
                        "description": "Custom voice instructions"
                    }
                },
                "required": ["text"]
            }
        },
        {
            "name": "stt_transcribe",
            "description": "Transcribe speech to text using OpenAI Whisper",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio_data": {
                        "type": "string",
                        "description": "Base64-encoded audio data"
                    },
                    "language": {
                        "type": "string",
                        "description": "Language code",
                        "default": "vi"
                    },
                    "source_format": {
                        "type": "string",
                        "description": "Audio format (webm, mp3, wav)",
                        "default": "webm"
                    }
                },
                "required": ["audio_data"]
            }
        },
        {
            "name": "tts_list_voices",
            "description": "List available TTS voices",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "required": []
            }
        },
        {
            "name": "tts_preprocess",
            "description": "Preprocess text for TTS",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to preprocess"
                    }
                },
                "required": ["text"]
            }
        },
        {
            "name": "get_pdf_book",
            "description": "Get PDF book/lesson content from storage",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Subject code (ttnt, vhnt, htlt, sd, block)",
                        "enum": ["ttnt", "vhnt", "htlt", "sd", "block"]
                    },
                    "class_id": {
                        "type": "string",
                        "description": "Class/grade ID (1-12)"
                    },
                    "lesson_type": {
                        "type": "string",
                        "description": "Lesson type: LT (Lý thuyết), TH (Thực hành)",
                        "enum": ["LT", "TH"]
                    },
                    "lesson": {
                        "type": "integer",
                        "description": "Lesson number",
                        "minimum": 1
                    },
                    "return_url": {
                        "type": "boolean",
                        "description": "Return URL or base64 content",
                        "default": True
                    }
                },
                "required": ["subject", "class_id", "lesson_type", "lesson"]
            }
        },
        {
            "name": "lms_get_scorm_url",
            "description": "Get SCORM launch URL for interactive learning content (học liệu số)",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "class_num": {
                        "type": "integer",
                        "description": "Class number (1-12)",
                        "minimum": 1,
                        "maximum": 12
                    },
                    "lesson_num": {
                        "type": "integer",
                        "description": "Lesson number",
                        "minimum": 1
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject code: TTNT, VHNT, HTLT, SDTGBH",
                        "enum": ["TTNT", "VHNT", "HTLT", "SDTGBH"],
                        "default": "TTNT"
                    },
                    "user_id": {
                        "type": "string",
                        "description": "Optional user identifier",
                        "default": "anonymous"
                    }
                },
                "required": ["class_num", "lesson_num", "subject"]
            }
        },
        {
            "name": "minio_exists",
            "description": "Check if a PDF file exists in MinIO storage",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Subject code (ttnt, vhnt, htlt, sd, block)",
                        "enum": ["ttnt", "vhnt", "htlt", "sd", "block"]
                    },
                    "class_id": {
                        "type": "string",
                        "description": "Class/grade ID (1-12)"
                    },
                    "lesson_type": {
                        "type": "string",
                        "description": "Lesson type: LT (Lý thuyết), TH (Thực hành)",
                        "enum": ["LT", "TH"]
                    },
                    "lesson": {
                        "type": "integer",
                        "description": "Lesson number",
                        "minimum": 1
                    }
                },
                "required": ["subject", "class_id", "lesson_type", "lesson"]
            }
        },
        {
            "name": "get_practice_data",
            "description": "Get practice data (bài tập thực hành) for interactive lessons. Returns lesson data, PDF URL, and page number matching aibuddy-ai format.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Subject code (ttnt, vhnt, htlt, sd, block)",
                        "enum": ["ttnt", "vhnt", "htlt", "sd", "block"]
                    },
                    "class_num": {
                        "type": "integer",
                        "description": "Class number (1-12)",
                        "minimum": 1,
                        "maximum": 12
                    },
                    "lesson_num": {
                        "type": "integer",
                        "description": "Lesson number",
                        "minimum": 1
                    }
                },
                "required": ["subject", "class_num", "lesson_num"]
            }
        }
    ]
