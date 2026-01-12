"""
Quiz MCP Tools
MCP tool registration for quiz functionality
"""
from typing import Dict, Any, List, Optional
import structlog

from .service import QuizService
from .evaluator import EvaluationService
from .hint_system import HintSystem, get_hint
from .progress import get_progress_tracker
from .question_types import QuestionType, MultipleChoiceQuestion

logger = structlog.get_logger(__name__)

# Global service instances
_quiz_service: Optional[QuizService] = None
_evaluation_service: Optional[EvaluationService] = None
_hint_system: Optional[HintSystem] = None


def get_quiz_service() -> QuizService:
    """Get or create quiz service"""
    global _quiz_service
    if _quiz_service is None:
        _quiz_service = QuizService()
    return _quiz_service


def get_evaluation_service() -> EvaluationService:
    """Get or create evaluation service"""
    global _evaluation_service
    if _evaluation_service is None:
        _evaluation_service = EvaluationService()
    return _evaluation_service


def get_hint_system() -> HintSystem:
    """Get or create hint system"""
    global _hint_system
    if _hint_system is None:
        _hint_system = HintSystem()
    return _hint_system


def register_quiz_tools(app):
    """
    Register quiz tools with MCP app.

    Args:
        app: MCP application instance
    """

    @app.tool()
    async def create_quiz(
        topic: str,
        subject: str,
        grade: int = 12,
        count: int = 5,
        difficulty: str = "medium",
        types: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Create a quiz on a topic.

        Args:
            topic: Quiz topic/subject matter
            subject: Subject code (ttnt, vhnt, htlt, sd, block)
            grade: Student grade level (6-12)
            count: Number of questions (1-10)
            difficulty: Difficulty level (easy, medium, hard)
            types: Question types (multiple_choice, true_false, etc.)

        Returns:
            Quiz with questions and metadata

        Example:
            create_quiz(
                topic="Machine Learning cơ bản",
                subject="ttnt",
                grade=12,
                count=5,
                difficulty="medium"
            )
        """
        service = get_quiz_service()
        return await service.create_quiz(
            topic=topic,
            subject=subject,
            grade=grade,
            count=count,
            difficulty=difficulty,
            types=types
        )

    @app.tool()
    async def evaluate_answer(
        question_id: str,
        question: str,
        student_answer: str,
        correct_answer: str,
        question_type: str = "multiple_choice"
    ) -> Dict[str, Any]:
        """
        Evaluate a student's answer.

        Args:
            question_id: Question identifier
            question: Question text
            student_answer: Student's submitted answer
            correct_answer: Expected correct answer
            question_type: Type of question (multiple_choice, true_false, essay)

        Returns:
            Evaluation result with score and feedback

        Example:
            evaluate_answer(
                question_id="q_abc123",
                question="Machine Learning là gì?",
                student_answer="A",
                correct_answer="A",
                question_type="multiple_choice"
            )
        """
        service = get_evaluation_service()
        return await service.evaluate(
            question_id=question_id,
            question=question,
            student_answer=student_answer,
            correct_answer=correct_answer,
            question_type=question_type
        )

    @app.tool()
    async def get_quiz_hint(
        question_id: str,
        question_text: str,
        difficulty: str = "medium",
        hint_count: int = 0,
        topic: str = "",
        correct_answer: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get a progressive hint for a question.

        Hint progression:
        - Level 0: Generic encouragement
        - Level 1: Question-specific hint
        - Level 2: Topic-related hint
        - Level 3+: Partial answer reveal

        Args:
            question_id: Question identifier
            question_text: The question text
            difficulty: Difficulty level (determines max hints)
            hint_count: Number of hints already given
            topic: Question topic
            correct_answer: Correct answer (for reveal)

        Returns:
            Hint or answer reveal

        Example:
            get_quiz_hint(
                question_id="q_abc123",
                question_text="Machine Learning là gì?",
                difficulty="medium",
                hint_count=0
            )
        """
        # Create a temporary question object
        question = MultipleChoiceQuestion(
            id=question_id,
            question=question_text,
            difficulty=difficulty,
            topic=topic,
            options={"A": "", "B": "", "C": "", "D": ""},
            correct_answer=correct_answer or "A"
        )

        system = get_hint_system()
        return system.get_hint(question, hint_count, correct_answer)

    @app.tool()
    async def get_quiz_progress(
        session_id: str,
        quiz_id: str
    ) -> Dict[str, Any]:
        """
        Get progress for a quiz session.

        Args:
            session_id: User session identifier
            quiz_id: Quiz identifier

        Returns:
            Quiz progress with scores and answers

        Example:
            get_quiz_progress(
                session_id="user_123",
                quiz_id="quiz_abc"
            )
        """
        tracker = get_progress_tracker()
        progress = tracker.get_progress(session_id, quiz_id)

        if not progress:
            return {
                "found": False,
                "message": "Không tìm thấy tiến trình bài kiểm tra"
            }

        return {
            "found": True,
            **progress
        }

    @app.tool()
    async def start_quiz_session(
        session_id: str,
        quiz_id: str,
        total_questions: int
    ) -> Dict[str, Any]:
        """
        Start a new quiz session for progress tracking.

        Args:
            session_id: User session identifier
            quiz_id: Quiz identifier
            total_questions: Total number of questions in quiz

        Returns:
            Initial progress state
        """
        tracker = get_progress_tracker()
        progress = tracker.start_quiz(session_id, quiz_id, total_questions)
        return progress

    @app.tool()
    async def record_quiz_answer(
        session_id: str,
        quiz_id: str,
        question_id: str,
        is_correct: bool,
        student_answer: str = "",
        score: float = 0.0
    ) -> Dict[str, Any]:
        """
        Record an answer in quiz progress.

        Args:
            session_id: User session identifier
            quiz_id: Quiz identifier
            question_id: Question identifier
            is_correct: Whether answer is correct
            student_answer: The student's answer
            score: Score for this answer

        Returns:
            Updated progress state
        """
        tracker = get_progress_tracker()
        progress = tracker.record_answer(
            session_id=session_id,
            quiz_id=quiz_id,
            question_id=question_id,
            is_correct=is_correct,
            student_answer=student_answer,
            score=score
        )
        return progress

    @app.tool()
    async def complete_quiz_session(
        session_id: str,
        quiz_id: str
    ) -> Dict[str, Any]:
        """
        Complete a quiz session and get final results.

        Args:
            session_id: User session identifier
            quiz_id: Quiz identifier

        Returns:
            Final quiz results with score
        """
        tracker = get_progress_tracker()
        progress = tracker.complete_quiz(session_id, quiz_id)
        return progress

    logger.info("quiz_tools_registered")
