"""
Intent Detection Utilities for Agent Commons.

Provides intent detection logic for classifying user queries.
Migrated from agent-base/nodes/intent.py.
"""

from enum import Enum
from typing import Dict, Any, Set, Optional, List, Tuple

from agent_commons.utils.logging import get_logger

logger = get_logger(__name__)


class Intent(str, Enum):
    """Agent intent types."""
    QUESTION_ANSWERING = "question_answering"
    QUIZ_CREATION = "quiz_creation"
    QUIZ_EVALUATION = "quiz_evaluation"
    CHITCHAT = "chitchat"
    HINT_REQUEST = "hint_request"
    UNKNOWN = "unknown"


# Intent keywords in Vietnamese and English
QUIZ_CREATION_KEYWORDS: Set[str] = {
    # Vietnamese
    "tạo quiz", "tạo câu hỏi", "tạo bài kiểm tra", "tạo đề thi",
    "làm quiz", "ra đề", "ra câu hỏi", "cho câu hỏi",
    "tạo bài tập", "cho bài tập",
    # English
    "create quiz", "make quiz", "generate quiz",
    "create questions", "make questions",
}

QUIZ_EVALUATION_KEYWORDS: Set[str] = {
    # Vietnamese
    "chấm điểm", "đánh giá", "kiểm tra câu trả lời",
    "đúng không", "sai không", "đúng hay sai",
    "chấm bài", "chấm đề", "xem kết quả",
    # English
    "evaluate", "check answer", "grade",
    "is this correct", "am i right",
}

CHITCHAT_KEYWORDS: Set[str] = {
    # Vietnamese greetings
    "xin chào", "chào", "hello", "hi", "hey",
    "tạm biệt", "bye", "goodbye",
    "khỏe không", "bạn khỏe không",
    "cảm ơn", "thank", "thanks",
    # Identity
    "bạn là ai", "tên gì", "ai đó", "giới thiệu",
    "who are you", "what's your name",
    # Emotions
    "buồn quá", "vui quá", "chán", "mệt",
}

HINT_KEYWORDS: Set[str] = {
    # Vietnamese
    "gợi ý", "cho gợi ý", "gợi ý đi",
    "hint", "giúp mình", "giúp đi",
    "không biết", "chịu", "bí rồi",
    # English
    "give hint", "help me", "i don't know",
}


def detect_intent(
    query: str,
    custom_keywords: Optional[Dict[Intent, Set[str]]] = None,
) -> Tuple[Intent, Optional[str]]:
    """
    Detect intent from user query.

    Intents (in priority order):
    1. quiz_creation: Creating quizzes
    2. quiz_evaluation: Evaluating answers
    3. chitchat: Casual conversation
    4. hint_request: Asking for hints
    5. question_answering: Default for learning queries

    Args:
        query: User query string
        custom_keywords: Optional custom keyword sets to override defaults

    Returns:
        Tuple of (detected Intent, matched keyword or None)

    Example:
        intent, keyword = detect_intent("Tạo quiz về AI")
        # Returns: (Intent.QUIZ_CREATION, "tạo quiz")
    """
    query_lower = query.lower().strip()

    if not query_lower:
        return Intent.UNKNOWN, None

    # Use custom keywords if provided, otherwise use defaults
    quiz_creation = (
        custom_keywords.get(Intent.QUIZ_CREATION, QUIZ_CREATION_KEYWORDS)
        if custom_keywords
        else QUIZ_CREATION_KEYWORDS
    )
    quiz_evaluation = (
        custom_keywords.get(Intent.QUIZ_EVALUATION, QUIZ_EVALUATION_KEYWORDS)
        if custom_keywords
        else QUIZ_EVALUATION_KEYWORDS
    )
    chitchat = (
        custom_keywords.get(Intent.CHITCHAT, CHITCHAT_KEYWORDS)
        if custom_keywords
        else CHITCHAT_KEYWORDS
    )
    hint = (
        custom_keywords.get(Intent.HINT_REQUEST, HINT_KEYWORDS)
        if custom_keywords
        else HINT_KEYWORDS
    )

    # Check for quiz creation
    for keyword in quiz_creation:
        if keyword in query_lower:
            logger.debug("intent_detected", intent="quiz_creation", keyword=keyword)
            return Intent.QUIZ_CREATION, keyword

    # Check for quiz evaluation
    for keyword in quiz_evaluation:
        if keyword in query_lower:
            logger.debug("intent_detected", intent="quiz_evaluation", keyword=keyword)
            return Intent.QUIZ_EVALUATION, keyword

    # Check for chitchat
    for keyword in chitchat:
        if keyword in query_lower:
            logger.debug("intent_detected", intent="chitchat", keyword=keyword)
            return Intent.CHITCHAT, keyword

    # Check for hint request
    for keyword in hint:
        if keyword in query_lower:
            logger.debug("intent_detected", intent="hint_request", keyword=keyword)
            return Intent.HINT_REQUEST, keyword

    # Default to question answering
    logger.debug("intent_detected", intent="question_answering")
    return Intent.QUESTION_ANSWERING, None


def is_hint_request(query: str) -> bool:
    """
    Check if query is a hint request.

    Args:
        query: User query string

    Returns:
        True if query contains hint keywords
    """
    query_lower = query.lower()
    return any(kw in query_lower for kw in HINT_KEYWORDS)


def is_chitchat(query: str) -> bool:
    """
    Check if query is chitchat/casual conversation.

    Args:
        query: User query string

    Returns:
        True if query is chitchat
    """
    query_lower = query.lower()
    return any(kw in query_lower for kw in CHITCHAT_KEYWORDS)


def requires_kb_search(intent: Intent) -> bool:
    """
    Check if intent requires knowledge base search.

    Args:
        intent: Detected intent

    Returns:
        True if KB search is needed
    """
    # Chitchat doesn't need KB search
    return intent not in {Intent.CHITCHAT, Intent.UNKNOWN}


def get_intent_metadata(
    query: str,
    intent: Intent,
    keyword: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build intent metadata for state updates.

    Args:
        query: Original query
        intent: Detected intent
        keyword: Matched keyword (if any)

    Returns:
        Metadata dictionary
    """
    return {
        "intent": intent.value,
        "intent_keyword": keyword,
        "is_hint_request": intent == Intent.HINT_REQUEST or is_hint_request(query),
        "requires_kb_search": requires_kb_search(intent),
    }


class IntentDetector:
    """
    Configurable intent detector with custom keywords.

    Usage:
        detector = IntentDetector()
        detector.add_keywords(Intent.QUIZ_CREATION, {"custom keyword"})
        intent, keyword = detector.detect("user query")
    """

    def __init__(self):
        """Initialize with default keywords."""
        self._keywords: Dict[Intent, Set[str]] = {
            Intent.QUIZ_CREATION: set(QUIZ_CREATION_KEYWORDS),
            Intent.QUIZ_EVALUATION: set(QUIZ_EVALUATION_KEYWORDS),
            Intent.CHITCHAT: set(CHITCHAT_KEYWORDS),
            Intent.HINT_REQUEST: set(HINT_KEYWORDS),
        }

    def add_keywords(self, intent: Intent, keywords: Set[str]) -> None:
        """Add keywords for an intent."""
        if intent not in self._keywords:
            self._keywords[intent] = set()
        self._keywords[intent].update(keywords)

    def remove_keywords(self, intent: Intent, keywords: Set[str]) -> None:
        """Remove keywords from an intent."""
        if intent in self._keywords:
            self._keywords[intent] -= keywords

    def set_keywords(self, intent: Intent, keywords: Set[str]) -> None:
        """Set keywords for an intent (replaces existing)."""
        self._keywords[intent] = set(keywords)

    def detect(self, query: str) -> Tuple[Intent, Optional[str]]:
        """Detect intent using configured keywords."""
        return detect_intent(query, self._keywords)

    def get_metadata(self, query: str) -> Dict[str, Any]:
        """Detect intent and return full metadata."""
        intent, keyword = self.detect(query)
        return get_intent_metadata(query, intent, keyword)
