"""QA Bank configuration constants."""

import os
import logging

logger = logging.getLogger(__name__)

# QA Bank configuration (aligned with aibuddy-ai)
QA_BANK_ENABLED = os.getenv("QA_BANK_ENABLED", "true").lower() == "true"
QA_BANK_BASE_THRESHOLD = float(os.getenv("QA_BANK_BASE_THRESHOLD", "0.82"))
QA_BANK_MIN_THRESHOLD = float(os.getenv("QA_BANK_MIN_THRESHOLD", "0.70"))
QA_BANK_MAX_THRESHOLD = float(os.getenv("QA_BANK_MAX_THRESHOLD", "0.90"))
QA_BANK_COLLECTION = os.getenv("QA_BANK_COLLECTION", "qa_bank_collection")

# Performance optimization: Skip dense-only screening check
# When True: Single hybrid search (~220ms instead of ~600ms)
# When False: Dense check + Hybrid search (original aibuddy-ai logic)
# Default changed to True for better performance
QA_BANK_SKIP_DENSE_CHECK = os.getenv("QA_BANK_SKIP_DENSE_CHECK", "true").lower() == "true"

# Smart Hybrid Cache Settings
# Cache QA Bank results to avoid repeated searches for similar queries
QA_BANK_CACHE_ENABLED = os.getenv("QA_BANK_CACHE_ENABLED", "true").lower() == "true"
QA_BANK_CACHE_TTL_SECONDS = int(os.getenv("QA_BANK_CACHE_TTL_SECONDS", "300"))  # 5 minutes
QA_BANK_CACHE_MAX_SIZE = int(os.getenv("QA_BANK_CACHE_MAX_SIZE", "1000"))  # Max cached queries

# MCP Connection Pool Settings
QA_BANK_MCP_POOL_ENABLED = os.getenv("QA_BANK_MCP_POOL_ENABLED", "true").lower() == "true"
QA_BANK_MCP_POOL_SIZE = int(os.getenv("QA_BANK_MCP_POOL_SIZE", "5"))  # Max concurrent connections

# Import from centralized source (core.constants)
try:
    from core.constants import SUBJECT_MAP as QA_BANK_SUBJECT_MAP, NO_REFERENCE_TYPES
    QA_BANK_EXCLUDED_TYPES = NO_REFERENCE_TYPES
except ImportError:
    logger.warning("core.constants not available, using local QA_BANK_SUBJECT_MAP")
    # Fallback for environments without core library
    QA_BANK_EXCLUDED_TYPES = {
        "extract_from_book_bonus",
        "extract_from_aibuddy",
        "extract_from_block",
        "extract_from_sense",
    }
    QA_BANK_SUBJECT_MAP = {
        "vhnt": "Giáo dục văn hóa - nghệ thuật",
        "sd": "Sống đẹp theo gương Bác Hồ",
        "sđ": "Sống đẹp theo gương Bác Hồ",  # Vietnamese đ variant
        "htlt": "Hành trình lí tưởng - Tuổi trẻ Việt Nam",
        "ttnt": "Trí tuệ nhân tạo",
        "block": "Lập trình trực quan",
    }
