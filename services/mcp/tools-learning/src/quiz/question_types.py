"""
Question Types and Schemas
Defines all supported question types for quizzes
"""
from enum import Enum
from typing import List, Dict, Optional, Any, Union
from pydantic import BaseModel, Field


class QuestionType(str, Enum):
    """Supported question types"""
    MULTIPLE_CHOICE = "multiple_choice"
    TRUE_FALSE = "true_false"
    TRUE_FALSE_TABLE = "true_false_table"
    MATCHING = "matching"
    ESSAY = "essay"
    TASK = "task"


class QuizQuestion(BaseModel):
    """Base quiz question model"""
    id: str = Field(description="Unique question identifier")
    type: QuestionType = Field(description="Question type")
    question: str = Field(description="Question text")
    difficulty: str = Field(default="medium", description="Difficulty level")
    topic: str = Field(default="", description="Topic/subject area")
    hint: Optional[str] = Field(default=None, description="Hint for the question")
    explanation: Optional[str] = Field(default=None, description="Explanation for the answer")


class MultipleChoiceQuestion(QuizQuestion):
    """Multiple choice question (A/B/C/D)"""
    type: QuestionType = QuestionType.MULTIPLE_CHOICE
    options: Dict[str, str] = Field(
        description="Options dictionary (A, B, C, D)",
        default_factory=lambda: {"A": "", "B": "", "C": "", "D": ""}
    )
    correct_answer: str = Field(description="Correct option letter (A/B/C/D)")


class TrueFalseQuestion(QuizQuestion):
    """True/False question"""
    type: QuestionType = QuestionType.TRUE_FALSE
    correct_answer: bool = Field(description="Correct answer (True/False)")


class TrueFalseTableQuestion(QuizQuestion):
    """True/False table with multiple statements"""
    type: QuestionType = QuestionType.TRUE_FALSE_TABLE
    statements: List[str] = Field(description="List of statements")
    correct_answers: List[bool] = Field(description="Correct answers for each statement")


class MatchingQuestion(QuizQuestion):
    """Matching question (left column to right column)"""
    type: QuestionType = QuestionType.MATCHING
    left_items: List[str] = Field(description="Left column items")
    right_items: List[str] = Field(description="Right column items (shuffled)")
    correct_mapping: Dict[int, int] = Field(
        description="Correct mapping (left index -> right index)"
    )


class EssayQuestion(QuizQuestion):
    """Essay/Open-ended question"""
    type: QuestionType = QuestionType.ESSAY
    rubric: Optional[str] = Field(
        default=None,
        description="Grading rubric"
    )
    sample_answer: Optional[str] = Field(
        default=None,
        description="Sample answer for reference"
    )
    keywords: List[str] = Field(
        default_factory=list,
        description="Expected keywords in answer"
    )


class TaskQuestion(QuizQuestion):
    """Task-based question (practical exercise)"""
    type: QuestionType = QuestionType.TASK
    instructions: str = Field(description="Detailed instructions")
    expected_output: Optional[str] = Field(
        default=None,
        description="Expected output/result"
    )
    code_template: Optional[str] = Field(
        default=None,
        description="Code template if applicable"
    )


# Type alias for any question type
AnyQuestion = Union[
    MultipleChoiceQuestion,
    TrueFalseQuestion,
    TrueFalseTableQuestion,
    MatchingQuestion,
    EssayQuestion,
    TaskQuestion
]


def create_question(
    question_type: QuestionType,
    **kwargs
) -> AnyQuestion:
    """
    Factory function to create question by type.

    Args:
        question_type: Type of question to create
        **kwargs: Question parameters

    Returns:
        Question instance
    """
    type_map = {
        QuestionType.MULTIPLE_CHOICE: MultipleChoiceQuestion,
        QuestionType.TRUE_FALSE: TrueFalseQuestion,
        QuestionType.TRUE_FALSE_TABLE: TrueFalseTableQuestion,
        QuestionType.MATCHING: MatchingQuestion,
        QuestionType.ESSAY: EssayQuestion,
        QuestionType.TASK: TaskQuestion,
    }

    question_class = type_map.get(question_type)
    if not question_class:
        raise ValueError(f"Unknown question type: {question_type}")

    return question_class(**kwargs)
