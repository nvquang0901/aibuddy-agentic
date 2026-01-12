"""
LMS Service Package
LMS integration for SCORM content
"""
from .config import LMSConfig, get_lms_config
from .service import LMSService, get_lms_service

__all__ = [
    "LMSConfig",
    "get_lms_config",
    "LMSService",
    "get_lms_service",
]
