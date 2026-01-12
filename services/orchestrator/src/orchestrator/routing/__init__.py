"""Routing module for message routing logic."""

from orchestrator.routing.patterns import (
    MUSIC_PATTERN,
    SCORM_PATTERN,
    BOOK_PATTERNS,
    QUIZ_ANSWER_PATTERN,
    SUMMARY_KEYWORDS,
    THEORY_KEYWORDS,
    PRACTICE_KEYWORDS,
    QUIZ_CREATION_KEYWORDS,
)
from orchestrator.routing.keywords import ROUTING_KEYWORDS, score_by_keywords
from orchestrator.routing.protocols import IRouter
from orchestrator.routing.router import Router, RoutingContext

__all__ = [
    # Patterns
    "MUSIC_PATTERN",
    "SCORM_PATTERN",
    "BOOK_PATTERNS",
    "QUIZ_ANSWER_PATTERN",
    "SUMMARY_KEYWORDS",
    "THEORY_KEYWORDS",
    "PRACTICE_KEYWORDS",
    "QUIZ_CREATION_KEYWORDS",
    "ROUTING_KEYWORDS",
    # Functions
    "score_by_keywords",
    # Classes
    "Router",
    "RoutingContext",
    "IRouter",
]
