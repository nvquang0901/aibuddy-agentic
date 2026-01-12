"""
API Routes Package
"""
from .chat_stream import router as chat_stream_router
from .multimodal import multimodal_router
from .progress import progress_router
from .analytics import analytics_router
from .book import book_router
from .lms import lms_router
from .speak import speak_router
from .sessions import sessions_router

__all__ = [
    "chat_stream_router",
    "multimodal_router",
    "progress_router",
    "analytics_router",
    "book_router",
    "lms_router",
    "speak_router",
    "sessions_router",
]
