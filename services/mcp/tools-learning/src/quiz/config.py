"""
Quiz Configuration
"""
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class QuizConfig(BaseSettings):
    """Quiz module configuration"""

    # Quiz generation settings
    max_questions_per_quiz: int = Field(
        default=10,
        validation_alias=AliasChoices("QUIZ_MAX_QUESTIONS_PER_QUIZ", "quiz_max_questions_per_quiz"),
    )
    default_question_count: int = Field(
        default=5,
        validation_alias=AliasChoices("QUIZ_DEFAULT_QUESTION_COUNT", "quiz_default_question_count"),
    )
    default_difficulty: str = Field(
        default="medium",
        validation_alias=AliasChoices("QUIZ_DEFAULT_DIFFICULTY", "quiz_default_difficulty"),
    )

    # Hint limits by difficulty
    hint_limit_easy: int = Field(
        default=2,
        validation_alias=AliasChoices("QUIZ_HINT_LIMIT_EASY", "quiz_hint_limit_easy"),
    )
    hint_limit_medium: int = Field(
        default=3,
        validation_alias=AliasChoices("QUIZ_HINT_LIMIT_MEDIUM", "quiz_hint_limit_medium"),
    )
    hint_limit_hard: int = Field(
        default=4,
        validation_alias=AliasChoices("QUIZ_HINT_LIMIT_HARD", "quiz_hint_limit_hard"),
    )

    # Evaluation settings
    fuzzy_threshold: int = Field(
        default=80,  # Fuzzy matching threshold (0-100)
        validation_alias=AliasChoices("QUIZ_FUZZY_THRESHOLD", "quiz_fuzzy_threshold"),
    )

    # Essay evaluation settings
    essay_max_score: int = Field(
        default=10,
        validation_alias=AliasChoices("QUIZ_ESSAY_MAX_SCORE", "quiz_essay_max_score"),
    )
    essay_main_ideas_weight: float = Field(
        default=0.5,  # 5 points
        validation_alias=AliasChoices("QUIZ_ESSAY_MAIN_IDEAS_WEIGHT", "quiz_essay_main_ideas_weight"),
    )
    essay_details_weight: float = Field(
        default=0.3,  # 3 points
        validation_alias=AliasChoices("QUIZ_ESSAY_DETAILS_WEIGHT", "quiz_essay_details_weight"),
    )
    essay_presentation_weight: float = Field(
        default=0.2,  # 2 points
        validation_alias=AliasChoices("QUIZ_ESSAY_PRESENTATION_WEIGHT", "quiz_essay_presentation_weight"),
    )

    # LLM settings
    llm_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("QUIZ_LLM_MODEL", "quiz_llm_model"),
    )
    llm_temperature: float = Field(
        default=0.7,
        validation_alias=AliasChoices("QUIZ_LLM_TEMPERATURE", "quiz_llm_temperature"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Hint limits mapping
HINT_LIMITS = {
    "easy": 2,
    "medium": 3,
    "hard": 4,
}


# Singleton instance
_config: QuizConfig = None


def get_quiz_config() -> QuizConfig:
    """Get quiz config singleton"""
    global _config
    if _config is None:
        _config = QuizConfig()
    return _config


def get_hint_limit(difficulty: str) -> int:
    """Get hint limit for difficulty level"""
    return HINT_LIMITS.get(difficulty.lower(), HINT_LIMITS["medium"])


def reset_quiz_config() -> None:
    """Reset quiz config singleton for test isolation."""
    global _config
    _config = None
