"""
Keyword Definitions for Intent Detection
Vietnamese and English keywords for each intent type
"""
from typing import Set

# Quiz creation keywords
QUIZ_CREATION_KEYWORDS: Set[str] = {
    # Vietnamese
    "tạo quiz", "tạo câu hỏi", "tạo bài kiểm tra", "tạo đề thi",
    "làm quiz", "ra đề", "ra câu hỏi", "cho câu hỏi",
    "tạo bài tập", "cho bài tập", "đề bài", "ra bài tập",
    "tạo trắc nghiệm", "làm trắc nghiệm",
    # English
    "create quiz", "make quiz", "generate quiz",
    "create questions", "make questions", "generate questions",
    "create test", "make test",
}

# Quiz evaluation keywords
QUIZ_EVALUATION_KEYWORDS: Set[str] = {
    # Vietnamese
    "chấm điểm", "đánh giá", "kiểm tra câu trả lời",
    "đúng không", "sai không", "đúng hay sai",
    "chấm bài", "chấm đề", "xem kết quả",
    "có đúng không", "đáp án đúng chưa",
    # English
    "evaluate", "check answer", "grade", "score",
    "is this correct", "am i right", "is my answer correct",
}

# Chitchat keywords
CHITCHAT_KEYWORDS: Set[str] = {
    # Vietnamese greetings
    "xin chào", "chào", "hello", "hi", "hey",
    "tạm biệt", "bye", "goodbye", "bái bai",
    "khỏe không", "bạn khỏe không", "có khỏe không",
    "cảm ơn", "thank", "thanks", "cám ơn",
    # Identity
    "bạn là ai", "tên gì", "ai đó", "giới thiệu",
    "who are you", "what's your name", "what is your name",
    "mày là ai", "tên là gì",
    # Emotions/small talk
    "buồn quá", "vui quá", "chán", "mệt",
    "thời tiết", "hôm nay",
}

# Hint request keywords
HINT_KEYWORDS: Set[str] = {
    # Vietnamese
    "gợi ý", "cho gợi ý", "gợi ý đi", "gợi ý cho em",
    "hint", "giúp mình", "giúp đi", "giúp em",
    "không biết", "chịu", "bí rồi", "khó quá",
    "cho em gợi ý", "gợi ý với", "gợi ý nha",
    # English
    "give hint", "help me", "i don't know",
    "give me a hint", "need a hint", "can you hint",
}


def get_all_keywords() -> dict[str, Set[str]]:
    """Get all keyword sets."""
    return {
        "quiz_creation": QUIZ_CREATION_KEYWORDS,
        "quiz_evaluation": QUIZ_EVALUATION_KEYWORDS,
        "chitchat": CHITCHAT_KEYWORDS,
        "hint": HINT_KEYWORDS,
    }
