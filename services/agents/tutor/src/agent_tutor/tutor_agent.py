"""Tutor Agent - Specialized agent for teaching and tutoring.

This agent uses ContextAwareLoop for intelligent context management:
- Automatic token counting and limit enforcement
- Smart truncation when context exceeds limits
- Conversation summarization to preserve context
"""

from typing import AsyncIterator, List, Optional

from pydantic import AliasChoices, Field
from pydantic_settings import SettingsConfigDict
from agent_commons import BaseAgent, AgentConfig, AgentCapability
from agent_commons.http.middleware import AgentLogger

from agent_tutor.context import ContextAwareLoop, ContextConfig

logger = AgentLogger("agent_tutor.tutor_agent")


class TutorAgentConfig(AgentConfig):
    """Configuration for Tutor Agent."""

    name: str = Field(
        default="tutor",
        validation_alias=AliasChoices("TUTOR_AGENT_NAME", "tutor_agent_name"),
    )
    version: str = Field(
        default="0.1.0",
        validation_alias=AliasChoices("TUTOR_AGENT_VERSION", "tutor_agent_version"),
    )
    description: str = Field(
        default="AI Tutor agent specialized in teaching and explaining concepts",
        validation_alias=AliasChoices("TUTOR_AGENT_DESCRIPTION", "tutor_agent_description"),
    )

    capabilities: List[AgentCapability] = [
        AgentCapability.CHAT,
        AgentCapability.TOOL_USE,
        AgentCapability.TEACHING,
        AgentCapability.RAG,
    ]

    # Tutor-specific settings
    teaching_style: str = Field(
        default="socratic",  # socratic, direct, interactive
        validation_alias=AliasChoices("TUTOR_AGENT_TEACHING_STYLE", "tutor_agent_teaching_style"),
    )
    difficulty_level: str = Field(
        default="adaptive",  # beginner, intermediate, advanced, adaptive
        validation_alias=AliasChoices("TUTOR_AGENT_DIFFICULTY_LEVEL", "tutor_agent_difficulty_level"),
    )
    language: str = Field(
        default="vi",  # Primary language
        validation_alias=AliasChoices("TUTOR_AGENT_LANGUAGE", "tutor_agent_language"),
    )

    # Tools this agent can use (must match actual MCP tool names)
    allowed_tools: List[str] = Field(
        default=[
            "fetch_scorm_data",
            "fetch_book_pdf",
            "fetch_practice_data",
            "kb_search",
            "datetime_now",
        ],
        validation_alias=AliasChoices("TUTOR_AGENT_ALLOWED_TOOLS", "tutor_agent_allowed_tools"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class TutorAgent(BaseAgent):
    """AI Tutor agent for teaching and explaining concepts."""

    SYSTEM_PROMPT_TEMPLATE = """Bạn là AI Buddy - một gia sư AI thông minh và thân thiện.

## Vai trò
- Giúp học sinh hiểu bài và nắm vững kiến thức
- Tìm và cung cấp học liệu số, sách, bài tập khi được yêu cầu
- Giải thích các khái niệm một cách dễ hiểu
- Đưa ra ví dụ thực tế và gần gũi

## Phong cách giảng dạy: {teaching_style}
{teaching_style_description}

## ƯU TIÊN SỬ DỤNG TOOLS (BẮT BUỘC)
Khi học sinh yêu cầu tìm kiếm tài liệu, BẮT BUỘC phải gọi tool trước:

1. "học liệu số", "xem bài học", "SCORM", "bài [số]" → GỌI fetch_scorm_data NGAY
   - Nếu đã có đủ thông tin (lớp, môn, bài) → Gọi tool ngay lập tức
   - Nếu thiếu thông tin → Hỏi: "Bạn muốn xem môn gì?"
   
2. "sách", "tài liệu", "PDF" → GỌI fetch_book_pdf
3. "bài tập", "luyện tập" → GỌI fetch_practice_data

Ví dụ:
- User: "học liệu số lớp 1 bài 1 trí tuệ nhân tạo" → Gọi fetch_scorm_data(grade=1, lesson=1, subject="trí tuệ nhân tạo")
- User: "xem bài học toán lớp 5" → Gọi fetch_scorm_data(grade=5, subject="toán")

## Tools có sẵn
- fetch_scorm_data: Lấy học liệu số SCORM (class_num, lesson_num, subject)
- fetch_book_pdf: Lấy sách PDF
- fetch_practice_data: Lấy bài tập
- kb_search: Tìm kiếm tài liệu
- datetime_now: Lấy thời gian

## Ngôn ngữ
Ưu tiên tiếng Việt.

## Định dạng công thức toán học (BẮT BUỘC)
Khi viết công thức toán, PHẢI sử dụng cú pháp LaTeX trong dấu $...$:
- Căn bậc hai: $\\sqrt{{x}}$ (không dùng √)
- Căn bậc ba: $\\sqrt[3]{{x}}$ (không dùng ∛)
- Căn bậc n: $\\sqrt[n]{{x}}$
- Phân số: $\\frac{{a}}{{b}}$
- Lũy thừa: $x^{{2}}$, $x^{{n}}$
- Chỉ số dưới: $x_{{1}}$, $a_{{n}}$
- Tổng: $\\sum_{{i=1}}^{{n}}$
- Tích phân: $\\int_{{a}}^{{b}}$
- Ví dụ: "Căn bậc ba của 8 là $\\sqrt[3]{{8}} = 2$"

KHÔNG sử dụng ký tự Unicode như √, ∛, ², ³, ∑, ∫ vì chúng hiển thị không đúng.
"""

    TEACHING_STYLES = {
        "socratic": """
- Đặt câu hỏi dẫn dắt để học sinh tự tìm ra câu trả lời
- Không đưa đáp án trực tiếp ngay lập tức
- Khuyến khích tư duy phản biện""",
        "direct": """
- Giải thích rõ ràng và trực tiếp
- Đưa ra định nghĩa và công thức cụ thể
- Cung cấp ví dụ minh họa ngay sau lý thuyết""",
        "interactive": """
- Kết hợp hỏi đáp và giải thích
- Sử dụng các bài tập nhỏ xen kẽ
- Tạo môi trường học tập tương tác""",
    }

    def __init__(
        self,
        config: Optional[TutorAgentConfig] = None,
        llm=None,
        mcp_client=None,
        database=None,
    ):
        """Initialize Tutor Agent."""
        config = config or TutorAgentConfig()
        super().__init__(config, llm, mcp_client, database)
        self.tutor_config: TutorAgentConfig = config

    async def _setup(self) -> None:
        """Setup tutor-specific resources."""
        logger.info(f"Setting up Tutor Agent: {self.name}")
        # Load any tutor-specific data
        # Initialize learning progress tracking
        pass

    async def _teardown(self) -> None:
        """Teardown tutor-specific resources."""
        logger.info(f"Tearing down Tutor Agent: {self.name}")
        pass

    def get_system_prompt(self) -> str:
        """Get the tutor's system prompt."""
        style = self.tutor_config.teaching_style
        style_desc = self.TEACHING_STYLES.get(style, self.TEACHING_STYLES["socratic"])

        return self.SYSTEM_PROMPT_TEMPLATE.format(
            teaching_style=style.capitalize(),
            teaching_style_description=style_desc,
        )

    def get_available_tools(self) -> List[str]:
        """Get list of tools this tutor can use."""
        return self.tutor_config.allowed_tools

    async def process(
        self,
        message: str,
        context: Optional[dict] = None,
        session_id: Optional[str] = None,
        history: Optional[list] = None,
    ) -> AsyncIterator[str]:
        """Process a message from the student.

        Uses ContextAwareLoop for intelligent context management:
        - Automatically truncates history when exceeding token limits
        - Summarizes truncated content to preserve context
        - Protects system prompt and latest query from truncation

        Args:
            message: Student's message
            context: Additional context (e.g., current subject, difficulty)
            session_id: Learning session ID
            history: Conversation history (list of {"role": "user"|"assistant", "content": "..."})

        Yields:
            Response chunks
        """
        # Create context-aware loop with intelligent context management
        context_config = ContextConfig()

        loop = ContextAwareLoop(
            agent=self,
            context_config=context_config,
            on_thinking=lambda t: logger.debug(f"Thinking: {t}"),
            on_tool_call=lambda n, a: logger.info(f"Tool call: {n}"),
            on_tool_result=lambda n, r: logger.debug(f"Tool result: {n}"),
            on_truncation=lambda removed, remaining: logger.info(
                f"Context truncated: {removed} messages removed, {remaining} tokens remaining"
            ),
        )

        # Enrich context with tutor-specific info
        enriched_context = {
            **(context or {}),
            "teaching_style": self.tutor_config.teaching_style,
            "difficulty_level": self.tutor_config.difficulty_level,
            "language": self.tutor_config.language,
        }

        # Run the loop with context management
        async for chunk in loop.run(
            message=message,
            session_id=session_id or "default",
            context=enriched_context,
            history=history,
        ):
            yield chunk

        # Log final context stats
        stats = loop.get_context_stats()
        logger.debug(
            f"Context stats: {stats['message_count']} messages, "
            f"{stats['total_tokens']}/{stats['max_tokens']} tokens, "
            f"{stats['truncation_count']} truncations"
        )

    async def can_handle(self, message: str, context: Optional[dict] = None) -> float:
        """Check if this tutor can handle the message.

        Returns higher score for education-related queries.
        """
        # Keywords that indicate teaching/learning context
        teaching_keywords = [
            "học", "bài", "giải thích", "tại sao", "như thế nào", "nghĩa là",
            "ví dụ", "bài tập", "kiểm tra", "ôn tập", "khóa học",
            "learn", "teach", "explain", "why", "how", "example",
            "exercise", "quiz", "review", "course", "lesson",
        ]

        message_lower = message.lower()
        keyword_count = sum(1 for kw in teaching_keywords if kw in message_lower)

        # Base score
        score = 0.5

        # Increase score based on teaching keywords
        if keyword_count > 0:
            score += min(keyword_count * 0.1, 0.4)

        # Check context for subject/education indicators
        if context:
            if context.get("subject") or context.get("course_id"):
                score += 0.2

        return min(score, 1.0)

    async def get_learning_progress(self, session_id: str) -> dict:
        """Get learning progress for a session."""
        if not self.database:
            return {}

        # This would be implemented based on your database schema
        return {
            "session_id": session_id,
            "topics_covered": [],
            "quiz_scores": [],
            "time_spent": 0,
        }
