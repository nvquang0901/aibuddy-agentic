"""
Quiz Service
Generates quizzes from knowledge base content
"""
import json
import uuid
from typing import Dict, Any, List, Optional
import structlog

from .config import get_quiz_config, QuizConfig
from .question_types import (
    QuestionType,
    QuizQuestion,
    MultipleChoiceQuestion,
    TrueFalseQuestion,
    AnyQuestion
)

logger = structlog.get_logger(__name__)


class QuizService:
    """
    Service for generating quizzes.

    Uses KB search to find relevant content and LLM to generate questions.
    """

    def __init__(
        self,
        kb_client: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        config: Optional[QuizConfig] = None
    ):
        """
        Initialize quiz service.

        Args:
            kb_client: Knowledge base client for content search
            llm_client: LLM client for question generation
            config: Quiz configuration
        """
        self.kb_client = kb_client
        self.llm_client = llm_client
        self.config = config or get_quiz_config()

    async def create_quiz(
        self,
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
            topic: Quiz topic
            subject: Subject code
            grade: Grade level
            count: Number of questions
            difficulty: Difficulty level
            types: List of question types to include

        Returns:
            Quiz with questions
        """
        # DEBUG: Log quiz creation start
        logger.debug(
            "[DEBUG] ========== QUIZ CREATE START ==========",
            topic=topic,
            subject=subject,
            grade=grade,
            count=count,
            difficulty=difficulty,
            types=types,
        )

        logger.info(
            "create_quiz",
            topic=topic,
            subject=subject,
            count=count,
            difficulty=difficulty
        )

        # Validate count
        count = min(count, self.config.max_questions_per_quiz)

        # Default question types
        if not types:
            types = [QuestionType.MULTIPLE_CHOICE.value, QuestionType.TRUE_FALSE.value]

        # Search for relevant KB content
        kb_content = await self._search_kb_content(topic, subject, grade)

        # Generate questions
        questions = await self._generate_questions(
            context=kb_content,
            topic=topic,
            grade=grade,
            count=count,
            difficulty=difficulty,
            types=types
        )

        quiz_id = str(uuid.uuid4())

        # DEBUG: Log quiz creation end
        logger.debug(
            "[DEBUG] ========== QUIZ CREATE END ==========",
            quiz_id=quiz_id,
            questions_generated=len(questions),
            topic=topic,
        )

        return {
            "quiz_id": quiz_id,
            "topic": topic,
            "subject": subject,
            "grade": grade,
            "difficulty": difficulty,
            "questions": [q.model_dump() if hasattr(q, 'model_dump') else q for q in questions],
            "total": len(questions)
        }

    async def _search_kb_content(
        self,
        topic: str,
        subject: str,
        grade: int
    ) -> str:
        """
        Search KB for relevant content.

        Args:
            topic: Search topic
            subject: Subject code
            grade: Grade level

        Returns:
            Formatted KB content
        """
        if not self.kb_client:
            return f"Chủ đề: {topic}"

        try:
            results = await self.kb_client.kb_search(
                query=topic,
                subject=subject,
                kb_id=grade,  # Using grade as KB ID
                top_k=5
            )

            return self._format_kb_content(results)

        except Exception as e:
            logger.error("kb_search_failed", error=str(e))
            return f"Chủ đề: {topic}"

    def _format_kb_content(self, results: List[Dict[str, Any]]) -> str:
        """Format KB search results as context"""
        if not results:
            return ""

        parts = ["Nội dung tham khảo:"]

        for i, result in enumerate(results, 1):
            content = result.get("content", "")
            title = result.get("metadata", {}).get("title", "")

            if title:
                parts.append(f"\n[{i}] {title}")
            parts.append(content)

        return "\n".join(parts)

    async def _generate_questions(
        self,
        context: str,
        topic: str,
        grade: int,
        count: int,
        difficulty: str,
        types: List[str]
    ) -> List[AnyQuestion]:
        """
        Generate quiz questions using LLM.

        Args:
            context: KB content for reference
            topic: Quiz topic
            grade: Grade level
            count: Number of questions
            difficulty: Difficulty level
            types: Question types to generate

        Returns:
            List of generated questions
        """
        if not self.llm_client:
            # Return sample questions without LLM
            return self._generate_sample_questions(topic, count, difficulty, types)

        prompt = self._build_generation_prompt(
            context=context,
            topic=topic,
            grade=grade,
            count=count,
            difficulty=difficulty,
            types=types
        )

        try:
            response = await self.llm_client.generate([
                {"role": "system", "content": "Bạn là giáo viên tạo câu hỏi kiểm tra."},
                {"role": "user", "content": prompt}
            ])

            questions = self._parse_questions(response, topic, difficulty)
            return questions

        except Exception as e:
            logger.error("question_generation_failed", error=str(e))
            return self._generate_sample_questions(topic, count, difficulty, types)

    def _build_generation_prompt(
        self,
        context: str,
        topic: str,
        grade: int,
        count: int,
        difficulty: str,
        types: List[str]
    ) -> str:
        """Build prompt for question generation"""
        types_str = ", ".join(types)

        return f"""Tạo {count} câu hỏi kiểm tra về chủ đề "{topic}" cho học sinh lớp {grade}.

**Nội dung tham khảo:**
{context}

**Yêu cầu:**
- Độ khó: {difficulty}
- Loại câu hỏi: {types_str}
- Mỗi câu hỏi phải có gợi ý (hint) và giải thích đáp án

**Format JSON:**
{{
    "questions": [
        {{
            "type": "multiple_choice",
            "question": "Câu hỏi?",
            "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
            "correct_answer": "A",
            "hint": "Gợi ý...",
            "explanation": "Giải thích..."
        }},
        {{
            "type": "true_false",
            "question": "Phát biểu đúng/sai?",
            "correct_answer": true,
            "hint": "Gợi ý...",
            "explanation": "Giải thích..."
        }}
    ]
}}

Trả về JSON hợp lệ."""

    def _parse_questions(
        self,
        response: str,
        topic: str,
        difficulty: str
    ) -> List[AnyQuestion]:
        """Parse LLM response into question objects"""
        try:
            # Extract JSON from response
            json_start = response.find("{")
            json_end = response.rfind("}") + 1

            if json_start == -1 or json_end == 0:
                raise ValueError("No JSON found in response")

            json_str = response[json_start:json_end]
            data = json.loads(json_str)

            questions = []
            raw_questions = data.get("questions", [])

            for i, q in enumerate(raw_questions):
                q_type = q.get("type", "multiple_choice")
                q_id = f"q_{uuid.uuid4().hex[:8]}"

                if q_type == "multiple_choice":
                    question = MultipleChoiceQuestion(
                        id=q_id,
                        question=q.get("question", ""),
                        options=q.get("options", {}),
                        correct_answer=q.get("correct_answer", "A"),
                        difficulty=difficulty,
                        topic=topic,
                        hint=q.get("hint"),
                        explanation=q.get("explanation")
                    )
                elif q_type == "true_false":
                    correct = q.get("correct_answer", True)
                    if isinstance(correct, str):
                        correct = correct.lower() in ["true", "đúng", "đ"]

                    question = TrueFalseQuestion(
                        id=q_id,
                        question=q.get("question", ""),
                        correct_answer=correct,
                        difficulty=difficulty,
                        topic=topic,
                        hint=q.get("hint"),
                        explanation=q.get("explanation")
                    )
                else:
                    # Default to multiple choice
                    question = MultipleChoiceQuestion(
                        id=q_id,
                        question=q.get("question", ""),
                        options=q.get("options", {"A": "", "B": "", "C": "", "D": ""}),
                        correct_answer=q.get("correct_answer", "A"),
                        difficulty=difficulty,
                        topic=topic,
                        hint=q.get("hint"),
                        explanation=q.get("explanation")
                    )

                questions.append(question)

            return questions

        except Exception as e:
            logger.error("question_parsing_failed", error=str(e))
            return self._generate_sample_questions(topic, 3, difficulty, ["multiple_choice"])

    def _generate_sample_questions(
        self,
        topic: str,
        count: int,
        difficulty: str,
        types: List[str]
    ) -> List[AnyQuestion]:
        """Generate sample questions without LLM"""
        questions = []

        for i in range(count):
            q_id = f"q_{uuid.uuid4().hex[:8]}"

            if i % 2 == 0 and "multiple_choice" in types:
                question = MultipleChoiceQuestion(
                    id=q_id,
                    question=f"Câu hỏi mẫu {i+1} về {topic}?",
                    options={
                        "A": f"Đáp án A về {topic}",
                        "B": f"Đáp án B về {topic}",
                        "C": f"Đáp án C về {topic}",
                        "D": f"Đáp án D về {topic}"
                    },
                    correct_answer="A",
                    difficulty=difficulty,
                    topic=topic,
                    hint=f"Gợi ý: Liên quan đến {topic}",
                    explanation="Đây là câu hỏi mẫu."
                )
            else:
                question = TrueFalseQuestion(
                    id=q_id,
                    question=f"Phát biểu về {topic} là đúng?",
                    correct_answer=True,
                    difficulty=difficulty,
                    topic=topic,
                    hint=f"Gợi ý: Suy nghĩ về {topic}",
                    explanation="Đây là phát biểu mẫu."
                )

            questions.append(question)

        return questions
