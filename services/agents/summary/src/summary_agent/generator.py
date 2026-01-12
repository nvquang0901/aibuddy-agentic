"""
Summary Generator - LLM fallback for missing summaries.
Uses OpenAI to generate summaries from knowledge context.
"""
import os
from typing import Optional, List, Dict, Any
import structlog

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

logger = structlog.get_logger(__name__)


def _get_openai_api_key() -> Optional[str]:
    """Get OpenAI API key from centralized config."""
    try:
        from llm_core import get_llm_config
        return get_llm_config().openai_api_key
    except Exception:
        return None


# Summary generation prompt template
SUMMARY_PROMPT = """Bạn là một trợ lý giáo dục chuyên tổng hợp nội dung bài học.

Dựa trên các thông tin sau về Bài {lesson_num} Lớp {class_num}, hãy viết một bản tóm tắt bài học với cấu trúc:

## Mục tiêu bài học
- Liệt kê các mục tiêu chính

## Nội dung chính
- Các điểm quan trọng của bài

## Kết luận
- Tóm tắt ngắn gọn

---

Thông tin tham khảo:
{context}

---

Hãy viết bản tóm tắt bằng tiếng Việt, ngắn gọn và dễ hiểu cho học sinh."""


class SummaryGenerator:
    """Generates summaries using LLM when not found in knowledge base."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize SummaryGenerator.

        Args:
            api_key: OpenAI API key
            model: Model to use for generation
        """
        self.api_key = api_key or _get_openai_api_key()
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self._client: Optional[AsyncOpenAI] = None

    def _get_client(self) -> AsyncOpenAI:
        """Get or create OpenAI client."""
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed")

        if self._client is None:
            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def generate_summary(
        self,
        query: str,
        knowledge_results: List[Dict[str, Any]],
        class_num: int,
        lesson_num: int
    ) -> Dict[str, Any]:
        """
        Generate summary using LLM from knowledge context.

        Args:
            query: Original user query
            knowledge_results: Results from kb_search
            class_num: Class number
            lesson_num: Lesson number

        Returns:
            Generated summary result
        """
        if not OPENAI_AVAILABLE or not self.api_key:
            return {
                "success": False,
                "error": "OpenAI not available for summary generation",
                "generated": False
            }

        try:
            # Build context from knowledge results
            context_parts = []
            for i, result in enumerate(knowledge_results[:5]):  # Top 5 results
                content = result.get("content", "")
                if content:
                    context_parts.append(f"{i+1}. {content}")

            if not context_parts:
                return {
                    "success": False,
                    "error": "No knowledge context available for summary generation",
                    "generated": False
                }

            context = "\n\n".join(context_parts)

            # Build prompt
            prompt = SUMMARY_PROMPT.format(
                lesson_num=lesson_num,
                class_num=class_num,
                context=context
            )

            # Call LLM
            client = self._get_client()
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Bạn là một trợ lý giáo dục chuyên nghiệp."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.7
            )

            summary = response.choices[0].message.content

            logger.info(
                "summary_generated",
                class_num=class_num,
                lesson_num=lesson_num,
                summary_length=len(summary)
            )

            return {
                "success": True,
                "summary": summary,
                "generated": True,
                "source": "llm",
                "class_num": class_num,
                "lesson_num": lesson_num
            }

        except Exception as e:
            logger.error("summary_generation_failed", error=str(e))
            return {
                "success": False,
                "error": str(e),
                "generated": False
            }

    def is_ready(self) -> bool:
        """Check if generator is ready."""
        return OPENAI_AVAILABLE and self.api_key is not None
