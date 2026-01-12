"""
Behavior Mode Enums
Defines all configurable behavior modes for agents
"""
from enum import Enum


class IntentDetectionMode(str, Enum):
    """
    Intent detection mode determines how user intent is classified.

    - KEYWORD: Pure keyword matching (deterministic, fast, 100% reproducible)
    - LLM: Full LLM-based detection (flexible but non-deterministic, costly)
    - HYBRID: Keyword first, LLM fallback if confidence below threshold
    - KEYWORD_WITH_LLM_VERIFY: Keyword detection + LLM verification for accuracy
    """
    KEYWORD = "keyword"
    LLM = "llm"
    HYBRID = "hybrid"
    KEYWORD_WITH_LLM_VERIFY = "keyword_verify"


class KBSearchStrategy(str, Enum):
    """
    Knowledge Base search strategy determines when and how KB is searched.

    - ALWAYS: Always search KB for every query (current behavior, reliable)
    - INTENT_BASED: Search only for learning intents (skip chitchat)
    - LLM_DECIDES: Let LLM decide when to search (risky, may miss context)
    - PREFETCH_PLUS_LLM: Prefetch KB + allow limited additional searches (recommended)
    """
    ALWAYS = "always"
    INTENT_BASED = "intent_based"
    LLM_DECIDES = "llm_decides"
    PREFETCH_PLUS_LLM = "prefetch_plus_llm"


class ToolSelectionMode(str, Enum):
    """
    Tool selection mode determines how agents choose which tools to use.

    - FIXED_PIPELINE: Fixed tool sequence based on intent (deterministic)
    - GUIDED: LLM selects tools with guardrail constraints (balanced)
    - LLM_DRIVEN: Full LLM control over tool selection (flexible but risky)
    """
    FIXED_PIPELINE = "fixed"
    GUIDED = "guided"
    LLM_DRIVEN = "llm"


class DifficultyLevel(str, Enum):
    """Difficulty level for hint policy."""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


# Default hint limits per difficulty
HINT_LIMITS = {
    DifficultyLevel.EASY: 2,
    DifficultyLevel.MEDIUM: 3,
    DifficultyLevel.HARD: 4,
}
