"""
Quiz Progress Tracking
Tracks quiz progress for sessions
"""
from typing import Dict, Any, Optional, TypedDict
from datetime import datetime
import structlog

logger = structlog.get_logger(__name__)


class QuizProgress(TypedDict, total=False):
    """Quiz progress state"""
    session_id: str
    quiz_id: str
    questions_total: int
    questions_answered: int
    correct_count: int
    hints_used: int
    score: float
    completed: bool
    start_time: str
    end_time: Optional[str]
    answers: Dict[str, Dict[str, Any]]  # question_id -> answer details


class QuizProgressTracker:
    """
    Tracks quiz progress in memory.

    For persistent storage, extend with Redis or database backend.
    """

    def __init__(self):
        """Initialize progress tracker"""
        self._progress: Dict[str, QuizProgress] = {}

    def _get_key(self, session_id: str, quiz_id: str) -> str:
        """Generate storage key"""
        return f"{session_id}:{quiz_id}"

    def start_quiz(
        self,
        session_id: str,
        quiz_id: str,
        questions_total: int
    ) -> QuizProgress:
        """
        Start a new quiz session.

        Args:
            session_id: User session ID
            quiz_id: Quiz identifier
            questions_total: Total number of questions

        Returns:
            Initial progress state
        """
        key = self._get_key(session_id, quiz_id)

        progress: QuizProgress = {
            "session_id": session_id,
            "quiz_id": quiz_id,
            "questions_total": questions_total,
            "questions_answered": 0,
            "correct_count": 0,
            "hints_used": 0,
            "score": 0.0,
            "completed": False,
            "start_time": datetime.utcnow().isoformat(),
            "end_time": None,
            "answers": {}
        }

        self._progress[key] = progress

        logger.info(
            "quiz_started",
            session_id=session_id,
            quiz_id=quiz_id,
            total=questions_total
        )

        return progress

    def record_answer(
        self,
        session_id: str,
        quiz_id: str,
        question_id: str,
        is_correct: bool,
        student_answer: str = "",
        score: float = 0.0
    ) -> QuizProgress:
        """
        Record an answer for a question.

        Args:
            session_id: User session ID
            quiz_id: Quiz identifier
            question_id: Question identifier
            is_correct: Whether answer is correct
            student_answer: The student's answer
            score: Score for this answer

        Returns:
            Updated progress state
        """
        key = self._get_key(session_id, quiz_id)
        progress = self._progress.get(key)

        if not progress:
            # Start new quiz if not exists
            progress = self.start_quiz(session_id, quiz_id, questions_total=0)

        # Check if already answered
        if question_id not in progress["answers"]:
            progress["questions_answered"] += 1
            if is_correct:
                progress["correct_count"] += 1

        # Record answer
        progress["answers"][question_id] = {
            "is_correct": is_correct,
            "student_answer": student_answer,
            "score": score,
            "timestamp": datetime.utcnow().isoformat()
        }

        # Update score
        if progress["questions_total"] > 0:
            progress["score"] = progress["correct_count"] / progress["questions_total"]

        self._progress[key] = progress

        logger.debug(
            "answer_recorded",
            session_id=session_id,
            quiz_id=quiz_id,
            question_id=question_id,
            is_correct=is_correct
        )

        return progress

    def record_hint(
        self,
        session_id: str,
        quiz_id: str,
        question_id: str
    ) -> QuizProgress:
        """
        Record a hint usage.

        Args:
            session_id: User session ID
            quiz_id: Quiz identifier
            question_id: Question identifier

        Returns:
            Updated progress state
        """
        key = self._get_key(session_id, quiz_id)
        progress = self._progress.get(key)

        if not progress:
            progress = self.start_quiz(session_id, quiz_id, questions_total=0)

        progress["hints_used"] += 1
        self._progress[key] = progress

        logger.debug(
            "hint_recorded",
            session_id=session_id,
            quiz_id=quiz_id,
            question_id=question_id,
            total_hints=progress["hints_used"]
        )

        return progress

    def complete_quiz(
        self,
        session_id: str,
        quiz_id: str
    ) -> QuizProgress:
        """
        Mark quiz as completed and calculate final score.

        Args:
            session_id: User session ID
            quiz_id: Quiz identifier

        Returns:
            Final progress state
        """
        key = self._get_key(session_id, quiz_id)
        progress = self._progress.get(key)

        if not progress:
            raise ValueError(f"Quiz not found: {quiz_id}")

        progress["completed"] = True
        progress["end_time"] = datetime.utcnow().isoformat()

        # Final score calculation
        if progress["questions_total"] > 0:
            progress["score"] = progress["correct_count"] / progress["questions_total"]

        self._progress[key] = progress

        logger.info(
            "quiz_completed",
            session_id=session_id,
            quiz_id=quiz_id,
            score=progress["score"],
            correct=progress["correct_count"],
            total=progress["questions_total"]
        )

        return progress

    def get_progress(
        self,
        session_id: str,
        quiz_id: str
    ) -> Optional[QuizProgress]:
        """
        Get current progress for a quiz.

        Args:
            session_id: User session ID
            quiz_id: Quiz identifier

        Returns:
            Progress state or None if not found
        """
        key = self._get_key(session_id, quiz_id)
        return self._progress.get(key)

    def delete_progress(
        self,
        session_id: str,
        quiz_id: str
    ) -> bool:
        """
        Delete quiz progress.

        Args:
            session_id: User session ID
            quiz_id: Quiz identifier

        Returns:
            True if deleted, False if not found
        """
        key = self._get_key(session_id, quiz_id)
        if key in self._progress:
            del self._progress[key]
            return True
        return False


# Global tracker instance
_tracker: Optional[QuizProgressTracker] = None


def get_progress_tracker() -> QuizProgressTracker:
    """Get global progress tracker"""
    global _tracker
    if _tracker is None:
        _tracker = QuizProgressTracker()
    return _tracker
