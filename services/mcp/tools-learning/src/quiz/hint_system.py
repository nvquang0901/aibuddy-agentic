"""
Hint System
Progressive hint management for quiz questions
"""
from typing import Dict, Any, Optional
import structlog

from .config import HINT_LIMITS, get_hint_limit
from .question_types import QuizQuestion, QuestionType

logger = structlog.get_logger(__name__)


class HintSystem:
    """
    Manages progressive hints for quiz questions.

    Hint progression:
    - Level 0: Generic encouragement
    - Level 1: Question-specific hint
    - Level 2: Topic-related hint
    - Level 3+: Partial answer reveal
    - Max: Full answer reveal with explanation
    """

    GENERIC_HINTS = [
        "Hãy đọc lại câu hỏi và suy nghĩ kỹ.",
        "Hãy nhớ lại những gì đã học về chủ đề này.",
        "Đừng vội vàng, hãy phân tích từng phương án.",
    ]

    def __init__(self):
        """Initialize hint system"""
        pass

    def get_hint(
        self,
        question: QuizQuestion,
        hint_count: int,
        correct_answer: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get progressive hint for question.

        Args:
            question: The quiz question
            hint_count: Number of hints already given
            correct_answer: Correct answer (for reveal)

        Returns:
            Hint response dictionary
        """
        difficulty = question.difficulty.lower()
        max_hints = get_hint_limit(difficulty)

        logger.debug(
            "get_hint",
            question_id=question.id,
            hint_count=hint_count,
            max_hints=max_hints
        )

        # Check if should reveal answer
        if self.should_reveal(question, hint_count, explicit_request=False):
            return self._reveal_answer(question, correct_answer)

        # Progressive hints
        if hint_count == 0:
            # Generic encouragement
            import random
            content = random.choice(self.GENERIC_HINTS)
            return {
                "type": "hint",
                "level": 0,
                "content": content,
                "remaining_hints": max_hints - hint_count - 1
            }

        elif hint_count == 1:
            # Question-specific hint
            if question.hint:
                content = question.hint
            else:
                content = f"Suy nghĩ về {question.topic}" if question.topic else "Hãy đọc kỹ đề bài."
            return {
                "type": "hint",
                "level": 1,
                "content": content,
                "remaining_hints": max_hints - hint_count - 1
            }

        elif hint_count == 2:
            # Topic-related hint
            topic = question.topic or "nội dung"
            content = f"Gợi ý: Đáp án liên quan đến {topic}."
            return {
                "type": "hint",
                "level": 2,
                "content": content,
                "remaining_hints": max_hints - hint_count - 1
            }

        else:
            # Partial answer reveal
            return self._partial_reveal(question, correct_answer, max_hints - hint_count)

    def _partial_reveal(
        self,
        question: QuizQuestion,
        correct_answer: Optional[str],
        remaining: int
    ) -> Dict[str, Any]:
        """Generate partial answer reveal"""
        if not correct_answer:
            return {
                "type": "hint",
                "level": 3,
                "content": "Bạn đã dùng hết gợi ý. Hãy cố gắng đưa ra câu trả lời tốt nhất!",
                "remaining_hints": 0
            }

        # Reveal based on question type
        if question.type == QuestionType.MULTIPLE_CHOICE:
            content = f"Đáp án đúng là một trong các lựa chọn: {correct_answer[0]}..."
        elif question.type == QuestionType.TRUE_FALSE:
            first_letter = "Đ" if str(correct_answer).lower() in ["true", "đúng", "đ"] else "S"
            content = f"Đáp án bắt đầu bằng: {first_letter}..."
        else:
            # For text answers
            preview = correct_answer[:min(3, len(correct_answer))]
            content = f"Đáp án bắt đầu bằng: {preview}..."

        return {
            "type": "hint",
            "level": 3,
            "content": content,
            "remaining_hints": max(0, remaining - 1)
        }

    def _reveal_answer(
        self,
        question: QuizQuestion,
        correct_answer: Optional[str]
    ) -> Dict[str, Any]:
        """Reveal full answer with explanation"""
        if question.type == QuestionType.MULTIPLE_CHOICE:
            answer_text = f"Đáp án đúng là: {correct_answer}"
        elif question.type == QuestionType.TRUE_FALSE:
            if str(correct_answer).lower() in ["true", "đúng", "đ", "1"]:
                answer_text = "Đáp án đúng là: Đúng"
            else:
                answer_text = "Đáp án đúng là: Sai"
        else:
            answer_text = f"Đáp án đúng là: {correct_answer}"

        return {
            "type": "answer",
            "content": answer_text,
            "explanation": question.explanation or "Không có giải thích chi tiết.",
            "remaining_hints": 0
        }

    def should_reveal(
        self,
        question: QuizQuestion,
        hint_count: int,
        explicit_request: bool = False
    ) -> bool:
        """
        Check if answer should be revealed.

        Args:
            question: The quiz question
            hint_count: Number of hints already given
            explicit_request: Whether user explicitly requested answer

        Returns:
            True if answer should be revealed
        """
        if explicit_request:
            return True

        difficulty = question.difficulty.lower()
        max_hints = get_hint_limit(difficulty)

        return hint_count >= max_hints


# Module-level functions for convenience
def get_hint(
    question: QuizQuestion,
    hint_count: int,
    correct_answer: Optional[str] = None
) -> Dict[str, Any]:
    """Get hint for question"""
    system = HintSystem()
    return system.get_hint(question, hint_count, correct_answer)


def should_reveal(
    question: QuizQuestion,
    hint_count: int,
    explicit_request: bool = False
) -> bool:
    """Check if answer should be revealed"""
    system = HintSystem()
    return system.should_reveal(question, hint_count, explicit_request)
