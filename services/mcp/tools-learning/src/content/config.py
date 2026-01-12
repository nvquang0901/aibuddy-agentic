"""
Content Module Configuration.

Contains all constants, patterns, and mappings for content handling
(theory PDFs, practice data, SCORM content).
"""
import re
import logging
from typing import List, Dict, Literal

logger = logging.getLogger(__name__)

# ============================================
# Content Types
# ============================================
CONTENT_TYPES = Literal["auto", "general", "LT", "TH"]

# ============================================
# Theory Keywords (includes partial diacritic variations)
# ============================================
THEORY_KEYWORDS: List[str] = [
    # Full and no diacritics
    "lý thuyết", "lí thuyết", "ly thuyet", "li thuyet",
    # Partial diacritics (common input patterns)
    "ly thuyết", "lý thuyet", "li thuyết", "lí thuyet",
    "theory",
    # Prefixed versions
    "xem lý thuyết", "xem ly thuyet", "xem ly thuyết", "xem lý thuyet",
]

# ============================================
# Practice Keywords (includes partial diacritic variations)
# ============================================
PRACTICE_KEYWORDS: List[str] = [
    # Full and partial diacritics for thực hành
    "thực hành", "thuc hanh", "thực hanh", "thuc hành",
    # Full and partial diacritics for bài tập
    "bài tập", "bai tap", "bài tap", "bai tập",
    "bài tập thực hành", "bai tap thuc hanh", "btth",
    "practice",
    # làm bài tập variations
    "làm bài tập", "lam bai tap", "làm bai tập", "lam bài tập",
    # luyện tập variations
    "luyện tập", "luyen tap", "luyện tap", "luyen tập",
]

# ============================================
# SCORM Configuration
# ============================================
# Pattern: "scorm lop x bai y" or "hoc lieu (so)? lop x bai y" or "hoc lieu (so)? bai y lop x"
SCORM_PATTERN = re.compile(
    r'(?:scorm|hoc\s*lieu(?:\s*so)?)\s+'
    r'(?:lop\s+(\d+)\s+bai\s+(\d+)|bai\s+(\d+)\s+lop\s+(\d+))',
    re.IGNORECASE
)

SCORM_API_URL = "http://api-lms-dev.aibuddy.vn/scorm/view-url"

# Subject code mapping for SCORM API (lowercase -> uppercase)
SCORM_SUBJECT_MAP: Dict[str, str] = {
    "ttnt": "TTNT",
    "vhnt": "VHNT",
    "htlt": "HTLT",
    "sd": "SDTGBH",
}

# ============================================
# Book/Subject Patterns
# ============================================
# Book patterns for subject detection (matching aibuddy-ai config.py)
# Check specific subjects first, then ttnt last (to avoid "ai" matching "bai")
BOOK_PATTERNS: Dict[str, str] = {
    "vhnt": r"("
        r"giáo dục văn hóa\s*[-–]\s*nghệ thuật|"
        r"giao duc van hoa\s*[-–]\s*nghe thuat|"
        r"văn hóa nghệ thuật|"
        r"van hoa nghe thuat|"
        r"văn hóa nghê thuật|"
        r"nghệ thuật|"
        r"nghe thuat|"
        r"\bvhnt\b"
        r")",
    "htlt": r"("
        r"hành trình lý tưởng\s*[-–]\s*tuổi trẻ việt nam|"
        r"hanh trinh ly tuong\s*[-–]\s*tuoi tre viet nam|"
        r"hành trình lí tưởng|"
        r"hanh trinh li tuong|"
        r"hành trình lý tưởng|"
        r"hanh trinh ly tuong|"
        r"lý tưởng|"
        r"ly tuong|"
        r"lí tưởng|"
        r"li tuong|"
        r"\bhtlt\b"
        r")",
    "sd": r"("
        r"sống đẹp theo gương bác hồ|"
        r"song dep theo guong bac ho|"
        r"sống đẹp|"
        r"song dep|"
        r"gương bác hồ|"
        r"guong bac ho|"
        r"\bsd\b"
        r")",
    # ttnt last to avoid "ai" matching "bai" - use word boundary
    "ttnt": r"("
        r"trí tuệ nhân tạo|"
        r"tri tue nhan tao|"
        r"trí tuê nhân tạo|"
        r"\bai\b|"
        r"artificial intelligence|"
        r"\bttnt\b|"
        r"trí tuệ nhận tạo"  # typo handling
        r")",
}

# Subject display names - Import from centralized source (core.constants)
try:
    from core.constants import SUBJECT_MAP as SUBJECT_NAMES
except ImportError:
    logger.warning("core.constants not available, using local SUBJECT_NAMES")
    SUBJECT_NAMES: Dict[str, str] = {
        "ttnt": "Trí tuệ nhân tạo",
        "vhnt": "Giáo dục văn hóa - nghệ thuật",
        "htlt": "Hành trình lí tưởng - Tuổi trẻ Việt Nam",
        "sd": "Sống đẹp theo gương Bác Hồ",
        "sđ": "Sống đẹp theo gương Bác Hồ",  # Vietnamese đ variant
        "block": "Lập trình trực quan",
    }

# ============================================
# Practice Page Numbers
# ============================================
# Page numbers by class and lesson (from aibuddy-ai)
PRACTICE_PAGE_NUMBERS: Dict[str, Dict[str, int]] = {
    "1": {
        "1": 2, "3": 2, "4": 2, "5": 3, "6": 2, "7": 2,
        "8": 3, "9": 3, "10": 2, "11": 3, "12": 2, "13": 2
    },
    "2": {
        "2": 3, "3": 3, "4": 3, "5": 3, "8": 3
    },
    "3": {
        "2": 4
    }
}

# ============================================
# Valid Subjects
# ============================================
VALID_SUBJECTS = {"ttnt", "vhnt", "htlt", "sd", "block"}
