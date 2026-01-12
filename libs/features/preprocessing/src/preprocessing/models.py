"""
Data Models for Preprocessing Pipeline
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, TypedDict


@dataclass
class IntentResult:
    """Result of intent detection."""
    intent: str
    confidence: float
    method: str  # "keyword", "llm", or "hybrid"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_high_confidence(self, threshold: float = 0.8) -> bool:
        """Check if confidence is above threshold."""
        return self.confidence >= threshold


@dataclass
class KBPrefetchResult:
    """Result of KB prefetching."""
    results: List[Dict[str, Any]]
    search_count: int
    remaining_searches: int
    query_used: str = ""

    @property
    def has_results(self) -> bool:
        return len(self.results) > 0


class PreprocessedState(TypedDict, total=False):
    """State after preprocessing - ready for ReAct loop."""
    # Original input
    original_query: str
    normalized_query: str

    # Intent detection
    intent: str
    intent_confidence: float
    intent_method: str

    # KB prefetch
    kb_results: List[Dict[str, Any]]
    kb_context: str
    kb_search_remaining: int

    # Hint tracking
    hints_given: int
    max_hints: int
    is_hint_request: bool

    # Metadata
    subject: str
    grade: int
    session_id: str
    metadata: Dict[str, Any]


# Intent types
class Intent:
    """Standard intent values."""
    QUESTION_ANSWERING = "question_answering"
    QUIZ_CREATION = "quiz_creation"
    QUIZ_EVALUATION = "quiz_evaluation"
    CHITCHAT = "chitchat"

    @classmethod
    def all(cls) -> List[str]:
        return [
            cls.QUESTION_ANSWERING,
            cls.QUIZ_CREATION,
            cls.QUIZ_EVALUATION,
            cls.CHITCHAT,
        ]

    @classmethod
    def learning_intents(cls) -> List[str]:
        """Intents that require KB search."""
        return [
            cls.QUESTION_ANSWERING,
            cls.QUIZ_CREATION,
            cls.QUIZ_EVALUATION,
        ]
