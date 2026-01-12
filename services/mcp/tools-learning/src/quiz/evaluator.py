"""
Evaluation Service
Evaluates student answers against correct answers
"""
from typing import Dict, Any, Optional, List
import structlog

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

from .config import get_quiz_config
from .question_types import QuestionType
from ..search_kb.threshold import get_threshold_for_answer

logger = structlog.get_logger(__name__)


class EvaluationService:
    """
    Evaluates quiz answers.

    Supports:
    - Multiple choice (exact match)
    - True/False (normalized comparison)
    - True/False table (multiple statement evaluation)
    - Matching (complete mapping evaluation)
    - Essay (LLM-based with rubric)
    - General (fuzzy matching)
    """

    # Vietnamese True/False mappings
    TRUE_VALUES = {"true", "đúng", "đ", "1", "t", "yes", "có"}
    FALSE_VALUES = {"false", "sai", "s", "0", "f", "no", "không"}

    def __init__(self, llm_client: Optional[Any] = None):
        """
        Initialize evaluation service.

        Args:
            llm_client: LLM client for essay evaluation
        """
        self.llm_client = llm_client
        self.config = get_quiz_config()

    async def evaluate(
        self,
        question_id: str,
        question: str,
        student_answer: str,
        correct_answer: str,
        question_type: str
    ) -> Dict[str, Any]:
        """
        Evaluate a student's answer.

        Args:
            question_id: Question identifier
            question: Question text
            student_answer: Student's submitted answer
            correct_answer: Expected correct answer
            question_type: Type of question

        Returns:
            Evaluation result dictionary
        """
        logger.info(
            "evaluate_answer",
            question_id=question_id,
            question_type=question_type
        )

        try:
            q_type = QuestionType(question_type)
        except ValueError:
            q_type = None

        if q_type == QuestionType.MULTIPLE_CHOICE:
            return self._evaluate_mcq(question, student_answer, correct_answer)
        elif q_type == QuestionType.TRUE_FALSE:
            return self._evaluate_true_false(question, student_answer, correct_answer)
        elif q_type == QuestionType.ESSAY:
            return await self._evaluate_essay(question, student_answer, correct_answer)
        else:
            return await self._evaluate_general(question, student_answer, correct_answer)

    def _evaluate_mcq(
        self,
        question: str,
        student_answer: str,
        correct_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluate multiple choice question.

        Args:
            question: Question text
            student_answer: Student's answer (A/B/C/D)
            correct_answer: Correct answer (A/B/C/D)

        Returns:
            Evaluation result
        """
        # Normalize answers
        student_norm = student_answer.strip().upper()
        correct_norm = correct_answer.strip().upper()

        # Handle full option text (e.g., "A. Answer text")
        if len(student_norm) > 1 and student_norm[0].isalpha():
            student_norm = student_norm[0]

        is_correct = student_norm == correct_norm

        return {
            "is_correct": is_correct,
            "score": 1.0 if is_correct else 0.0,
            "feedback": "Chính xác!" if is_correct else f"Đáp án đúng là: {correct_answer}",
            "correct_answer": correct_answer,
            "student_answer": student_norm
        }

    def _evaluate_true_false(
        self,
        question: str,
        student_answer: str,
        correct_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluate true/false question.

        Handles Vietnamese variants: Đúng/Sai, Đ/S

        Args:
            question: Question text
            student_answer: Student's answer
            correct_answer: Correct answer

        Returns:
            Evaluation result
        """
        # Normalize student answer
        student_norm = student_answer.strip().lower()
        student_bool = student_norm in self.TRUE_VALUES

        # Normalize correct answer
        if isinstance(correct_answer, bool):
            correct_bool = correct_answer
        else:
            correct_norm = str(correct_answer).strip().lower()
            correct_bool = correct_norm in self.TRUE_VALUES

        is_correct = student_bool == correct_bool

        correct_text = "Đúng" if correct_bool else "Sai"

        return {
            "is_correct": is_correct,
            "score": 1.0 if is_correct else 0.0,
            "feedback": "Chính xác!" if is_correct else f"Đáp án đúng là: {correct_text}",
            "correct_answer": correct_text,
            "student_answer": "Đúng" if student_bool else "Sai"
        }

    def _evaluate_true_false_table(
        self,
        statements: List[str],
        student_answers: List[str],
        correct_answers: List[bool]
    ) -> Dict[str, Any]:
        """
        Evaluate true/false table.

        Args:
            statements: List of statements
            student_answers: Student's answers for each statement
            correct_answers: Correct answers for each statement

        Returns:
            Evaluation result
        """
        if len(student_answers) != len(correct_answers):
            return {
                "is_correct": False,
                "score": 0.0,
                "feedback": "Số lượng câu trả lời không khớp.",
                "correct_answers": correct_answers
            }

        results = []
        correct_count = 0

        for i, (student, correct) in enumerate(zip(student_answers, correct_answers)):
            student_bool = student.strip().lower() in self.TRUE_VALUES
            is_match = student_bool == correct
            if is_match:
                correct_count += 1
            results.append({
                "statement_index": i,
                "student_answer": student_bool,
                "correct_answer": correct,
                "is_correct": is_match
            })

        total = len(correct_answers)
        score = correct_count / total if total > 0 else 0

        return {
            "is_correct": correct_count == total,
            "score": score,
            "correct_count": correct_count,
            "total": total,
            "feedback": f"Đúng {correct_count}/{total} câu.",
            "details": results,
            "correct_answers": correct_answers
        }

    async def _evaluate_essay(
        self,
        question: str,
        student_answer: str,
        correct_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluate essay question using LLM.

        Rubric:
        - Main ideas (0-5 points)
        - Details/examples (0-3 points)
        - Presentation (0-2 points)

        Args:
            question: Question text
            student_answer: Student's essay
            correct_answer: Sample answer/rubric

        Returns:
            Evaluation result
        """
        if not self.llm_client:
            # Fallback to fuzzy matching
            return await self._evaluate_general(question, student_answer, correct_answer)

        prompt = f"""Đánh giá bài làm của học sinh theo rubric sau:

**Câu hỏi:**
{question}

**Đáp án mẫu/Rubric:**
{correct_answer}

**Bài làm của học sinh:**
{student_answer}

**Tiêu chí đánh giá:**
1. Ý chính (0-5 điểm): Có nêu được các ý chính không?
2. Chi tiết/Ví dụ (0-3 điểm): Có đưa ra chi tiết, ví dụ minh họa không?
3. Trình bày (0-2 điểm): Bài viết có rõ ràng, mạch lạc không?

Trả về JSON format:
{{
    "main_ideas_score": 0-5,
    "details_score": 0-3,
    "presentation_score": 0-2,
    "feedback": "Nhận xét chi tiết",
    "strengths": ["Điểm mạnh"],
    "improvements": ["Điểm cần cải thiện"]
}}"""

        try:
            response = await self.llm_client.generate([
                {"role": "system", "content": "Bạn là giáo viên chấm bài."},
                {"role": "user", "content": prompt}
            ])

            import json
            result = json.loads(response)

            main_score = result.get("main_ideas_score", 0)
            details_score = result.get("details_score", 0)
            presentation_score = result.get("presentation_score", 0)

            total_score = main_score + details_score + presentation_score
            max_score = self.config.essay_max_score

            return {
                "is_correct": total_score >= max_score * 0.6,  # Pass at 60%
                "score": total_score / max_score,
                "points": total_score,
                "max_points": max_score,
                "main_ideas_score": main_score,
                "details_score": details_score,
                "presentation_score": presentation_score,
                "feedback": result.get("feedback", ""),
                "strengths": result.get("strengths", []),
                "improvements": result.get("improvements", [])
            }

        except Exception as e:
            logger.error("essay_evaluation_failed", error=str(e))
            return await self._evaluate_general(question, student_answer, correct_answer)

    async def _evaluate_general(
        self,
        question: str,
        student_answer: str,
        correct_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluate general answer using fuzzy matching.

        Args:
            question: Question text
            student_answer: Student's answer
            correct_answer: Correct answer

        Returns:
            Evaluation result
        """
        # Normalize
        student_norm = student_answer.strip().lower()
        correct_norm = correct_answer.strip().lower()

        # Exact match
        if student_norm == correct_norm:
            return {
                "is_correct": True,
                "score": 1.0,
                "feedback": "Chính xác!",
                "correct_answer": correct_answer
            }

        # Fuzzy matching
        if RAPIDFUZZ_AVAILABLE:
            similarity = fuzz.ratio(student_norm, correct_norm)

            # Use dynamic threshold based on answer length (0-1 scale, convert to 0-100)
            dynamic_thresh = get_threshold_for_answer(student_answer)
            threshold = int(dynamic_thresh * 100)

            is_correct = similarity >= threshold
            score = similarity / 100

            if is_correct:
                feedback = "Gần đúng! Đáp án được chấp nhận."
            else:
                feedback = f"Đáp án đúng là: {correct_answer}"

            logger.debug(
                "fuzzy_evaluation",
                similarity=similarity,
                threshold=threshold,
                is_correct=is_correct
            )

            return {
                "is_correct": is_correct,
                "score": score,
                "similarity": similarity,
                "threshold": threshold,
                "feedback": feedback,
                "correct_answer": correct_answer
            }

        # No fuzzy matching available
        return {
            "is_correct": False,
            "score": 0.0,
            "feedback": f"Đáp án đúng là: {correct_answer}",
            "correct_answer": correct_answer
        }
