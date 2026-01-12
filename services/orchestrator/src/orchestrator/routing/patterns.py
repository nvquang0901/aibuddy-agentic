"""Regex patterns and keyword lists for routing."""

import re
from typing import Dict, List, Pattern

# Music pattern (chat.py:533-546)
MUSIC_PATTERN: Pattern = re.compile(
    r"(bat nhac|phat nhac|bat bai hat|phat bai hat|bật nhạc|phát nhạc|"
    r"bật bài hát|phát bài hát|nghe nhạc|nghe nhac|mở nhạc|mo nhac)",
    re.IGNORECASE
)

# SCORM pattern (chat.py:548-596)
SCORM_PATTERN: Pattern = re.compile(
    r'(?:scorm|hoc\s*lieu(?:\s*so)?|học\s*liệu(?:\s*số)?)\s+'
    r'(?:lop\s+(\d+)\s+bai\s+(\d+)|lớp\s+(\d+)\s+bài\s+(\d+)|'
    r'bai\s+(\d+)\s+lop\s+(\d+)|bài\s+(\d+)\s+lớp\s+(\d+))',
    re.IGNORECASE
)

# Book/Subject patterns (chat.py:50-55)
BOOK_PATTERNS: Dict[str, Pattern] = {
    "ttnt": re.compile(
        r"(trí tuệ nhân tạo|tri tue nhan tao|ttnt|artificial intelligence)",
        re.IGNORECASE
    ),
    "vhnt": re.compile(
        r"(văn hóa nghệ thuật|van hoa nghe thuat|vhnt|nghệ thuật|nghe thuat)",
        re.IGNORECASE
    ),
    "htlt": re.compile(
        r"(hành trình lý tưởng|hanh trinh ly tuong|htlt|lý tưởng|ly tuong)",
        re.IGNORECASE
    ),
    "sd": re.compile(
        r"(sống đẹp|song dep|gương bác hồ|guong bac ho|sdgbh|"
        r"bác hồ|bac ho|hồ chí minh|ho chi minh|"
        r"chủ tịch hồ chí minh|chu tich ho chi minh|"
        r"nguyễn tất thành|nguyen tat thanh|nguyễn ái quốc|nguyen ai quoc)",
        re.IGNORECASE
    ),
}

# Quiz answer pattern
QUIZ_ANSWER_PATTERN: Pattern = re.compile(
    r'(\d+)\s*[-:．.\s]\s*([A-Da-d])',
    re.IGNORECASE
)

# Summary keywords (chat.py:655-666)
SUMMARY_KEYWORDS: List[str] = [
    "tóm tắt", "tom tat", "summary", "summarize",
    "nội dung chính", "noi dung chinh", "main content",
    "khái quát", "khai quat", "tổng kết", "tong ket",
]

# Theory keywords (include partial diacritic combinations for robustness)
THEORY_KEYWORDS: List[str] = [
    # Full diacritics and no diacritics
    "lý thuyết", "ly thuyet", "lí thuyết", "li thuyet",
    # Partial diacritics (common input patterns)
    "ly thuyết", "lý thuyet", "li thuyết", "lí thuyet",
    "theory",
    # Prefixed versions
    "xem lý thuyết", "xem ly thuyet", "xem ly thuyết", "xem lý thuyet",
    "đọc lý thuyết", "doc ly thuyet", "đọc ly thuyết", "doc lý thuyết",
    # Book/sách keywords for theory content
    "xem sach", "xem sách", "doc sach", "đọc sách",
    "mo sach", "mở sách", "tai lieu", "tài liệu",
]

# Practice keywords (include partial diacritic combinations for robustness)
PRACTICE_KEYWORDS: List[str] = [
    # Full diacritics and no diacritics
    "thực hành", "thuc hanh",
    # Partial diacritics (common input patterns)
    "thực hanh", "thuc hành",
    "practice", "exercise",
    # Bài tập variations
    "làm bài tập", "lam bai tap", "làm bai tập", "lam bài tập",
    "bài tập", "bai tap", "bài tap", "bai tập",
]

# Quiz creation keywords
QUIZ_CREATION_KEYWORDS: List[str] = [
    "tạo quiz", "tao quiz", "tạo câu hỏi", "tao cau hoi",
    "create quiz", "make quiz", "generate quiz",
    "ra câu hỏi", "ra cau hoi", "đề bài", "de bai",
]
