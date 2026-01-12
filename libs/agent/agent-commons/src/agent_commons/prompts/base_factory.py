"""Base Prompt Factory for all agents.

Provides base class that integrates with llm-core's PromptComposer
while allowing agent-specific customization.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol
import structlog

from .react_prompts import (
    REACT_FORMAT_PROMPT,
    build_scratchpad,
    build_full_react_prompt,
    format_tool_descriptions,
)

logger = structlog.get_logger(__name__)


# =============================================================================
# PROTOCOLS
# =============================================================================

class PromptComposerProtocol(Protocol):
    """Protocol for llm-core PromptComposer."""

    def with_grade(self, grade: int) -> "PromptComposerProtocol":
        ...

    def with_subject(self, subject: str) -> "PromptComposerProtocol":
        ...

    def with_task(self, task: str) -> "PromptComposerProtocol":
        ...

    def with_context(self, context: Dict[str, Any]) -> "PromptComposerProtocol":
        ...

    def with_hints(self, include: bool) -> "PromptComposerProtocol":
        ...

    def with_emotions(self, include: bool) -> "PromptComposerProtocol":
        ...

    def build(self) -> Any:
        ...


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class PromptConfig:
    """Configuration for prompt building."""

    grade: int = 10
    subject: str = "ttnt"
    task: str = "question_answering"
    hints_given: int = 0
    max_hints: int = 3
    include_hints: bool = True
    include_emotions: bool = True
    include_react: bool = True
    language: str = "vi"  # vi or en


@dataclass
class BuiltPrompt:
    """Result of prompt building."""

    content: str
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    layers: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        return self.content

    def __len__(self) -> int:
        return len(self.content)


# =============================================================================
# BASE FACTORY
# =============================================================================

class BasePromptFactory(ABC):
    """Base class for agent prompt factories.

    Provides common functionality while allowing agent-specific customization.
    Integrates with llm-core's PromptComposer when available.

    Usage:
        class TTNTPromptFactory(BasePromptFactory):
            subject = "ttnt"

            def get_custom_layers(self) -> List[str]:
                return [self.CODE_GUIDELINES]
    """

    # Override in subclasses
    subject: str = "ttnt"
    default_task: str = "question_answering"

    # KB-only mode: If True, agent MUST answer from KB only (no LLM generation)
    # Override to True in agents like HTLT, SD
    kb_only_mode: bool = False

    # Common templates
    KB_CONTEXT_TEMPLATE = """
## Thông tin tham khảo:
{kb_context}
"""

    STUDENT_INFO_TEMPLATE = """
## Thông tin học sinh:
- Lớp: {grade}
- Gợi ý đã cho: {hints_given}/{max_hints}
"""

    HINT_EXHAUSTED_NOTE = """
## Lưu ý:
- Nếu học sinh hỏi gợi ý và đã hết lượt, khuyến khích họ tự suy nghĩ
"""

    def __init__(
        self,
        composer: Optional[PromptComposerProtocol] = None,
        use_llm_core: bool = True,
    ):
        """Initialize the factory.

        Args:
            composer: Optional PromptComposer instance from llm-core
            use_llm_core: Whether to try using llm-core's PromptComposer
        """
        self._composer = composer
        self._use_llm_core = use_llm_core
        self._init_composer()

    def _init_composer(self) -> None:
        """Initialize the prompt composer."""
        if self._composer is not None:
            return

        if not self._use_llm_core:
            return

        try:
            from llm_core import get_prompt_composer
            self._composer = get_prompt_composer()
            logger.info("prompt_factory_using_llm_core", subject=self.subject)
        except ImportError:
            logger.warning(
                "llm_core_not_available",
                message="Falling back to local prompts"
            )
        except Exception as e:
            logger.warning(
                "prompt_composer_init_failed",
                error=str(e),
                message="Falling back to local prompts"
            )

    # =========================================================================
    # ABSTRACT METHODS - Must be implemented by subclasses
    # =========================================================================

    @abstractmethod
    def get_system_prompt_template(self) -> str:
        """Get the base system prompt template for this agent.

        Returns:
            System prompt template string with placeholders
        """
        pass

    @abstractmethod
    def get_grade_prompts(self) -> Dict[int, str]:
        """Get grade-specific prompt additions.

        Returns:
            Dict mapping grade level to grade-specific prompt
        """
        pass

    # =========================================================================
    # OPTIONAL OVERRIDES
    # =========================================================================

    def get_custom_layers(self) -> List[str]:
        """Get additional custom layers for this agent.

        Override in subclasses to add agent-specific content.

        Returns:
            List of additional prompt strings to append
        """
        return []

    def preprocess_query(self, query: str) -> str:
        """Preprocess the query before building prompt.

        Override to add query preprocessing (e.g., politics detection).

        Args:
            query: Original user query

        Returns:
            Processed query
        """
        return query

    def should_refuse(self, query: str, kb_context: str) -> Optional[str]:
        """Check if query should be refused.

        Override to add content filtering (e.g., politics refusal).

        Args:
            query: User query
            kb_context: KB context available

        Returns:
            Refusal message if should refuse, None otherwise
        """
        return None

    # =========================================================================
    # MAIN BUILD METHODS
    # =========================================================================

    def build_system_prompt(
        self,
        config: PromptConfig,
        kb_context: str = "",
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> BuiltPrompt:
        """Build the system prompt.

        Args:
            config: Prompt configuration
            kb_context: Knowledge base context
            extra_context: Additional context variables

        Returns:
            BuiltPrompt with system prompt content
        """
        layers = []

        # Try using llm-core if available
        if self._composer is not None:
            try:
                return self._build_with_composer(config, kb_context, extra_context)
            except Exception as e:
                logger.warning(
                    "composer_build_failed",
                    error=str(e),
                    message="Falling back to local build"
                )

        # Fallback to local build
        return self._build_local(config, kb_context, extra_context)

    def _build_with_composer(
        self,
        config: PromptConfig,
        kb_context: str,
        extra_context: Optional[Dict[str, Any]],
    ) -> BuiltPrompt:
        """Build prompt using llm-core PromptComposer."""
        context = {
            "kb_context": kb_context,
            "hints_given": config.hints_given,
            "max_hints": config.max_hints,
            "grade": config.grade,
            **(extra_context or {}),
        }

        composed = (
            self._composer
            .with_grade(config.grade)
            .with_subject(self.subject)
            .with_task(config.task)
            .with_hints(config.include_hints)
            .with_emotions(config.include_emotions)
            .with_context(context)
            .build()
        )

        content = composed.content

        # Add custom layers
        for layer in self.get_custom_layers():
            content += f"\n\n{layer}"

        return BuiltPrompt(
            content=content,
            token_count=composed.token_count,
            metadata={
                "source": "llm_core",
                "grade": config.grade,
                "subject": self.subject,
                "task": config.task,
            },
            layers=["base", "grade", "subject", "task"] + ["custom"] * len(self.get_custom_layers()),
        )

    def _build_local(
        self,
        config: PromptConfig,
        kb_context: str,
        extra_context: Optional[Dict[str, Any]],
    ) -> BuiltPrompt:
        """Build prompt using local templates (fallback)."""
        parts = []
        layers = []

        # 1. Base system prompt
        system_template = self.get_system_prompt_template()
        parts.append(system_template)
        layers.append("system")

        # 2. KB context
        if kb_context:
            parts.append(self.KB_CONTEXT_TEMPLATE.format(kb_context=kb_context))
            layers.append("kb_context")

        # 3. Student info
        parts.append(self.STUDENT_INFO_TEMPLATE.format(
            grade=config.grade,
            hints_given=config.hints_given,
            max_hints=config.max_hints,
        ))
        layers.append("student_info")

        # 4. Grade-specific prompt
        grade_prompts = self.get_grade_prompts()
        grade_prompt = grade_prompts.get(config.grade, "")
        if grade_prompt:
            parts.append(grade_prompt)
            layers.append("grade")

        # 5. Hint exhausted note
        if config.include_hints:
            parts.append(self.HINT_EXHAUSTED_NOTE)
            layers.append("hints")

        # 6. Custom layers
        for custom in self.get_custom_layers():
            parts.append(custom)
            layers.append("custom")

        content = "\n".join(parts)

        return BuiltPrompt(
            content=content,
            token_count=len(content) // 4,  # Rough estimate
            metadata={
                "source": "local",
                "grade": config.grade,
                "subject": self.subject,
                "task": config.task,
            },
            layers=layers,
        )

    def build_react_prompt(
        self,
        system_prompt: str,
        query: str,
        scratchpad: str = "",
        tool_descriptions: str = "",
        use_vietnamese: bool = True,
    ) -> str:
        """Build full ReAct prompt.

        Args:
            system_prompt: Base system prompt
            query: User query
            scratchpad: ReAct history scratchpad
            tool_descriptions: Available tool descriptions
            use_vietnamese: Use Vietnamese ReAct format

        Returns:
            Full ReAct prompt string
        """
        from .react_prompts import REACT_FORMAT_PROMPT_VI

        react_format = REACT_FORMAT_PROMPT_VI if use_vietnamese else REACT_FORMAT_PROMPT

        return build_full_react_prompt(
            system_prompt=system_prompt,
            scratchpad=scratchpad,
            query=query,
            tool_descriptions=tool_descriptions,
            react_format=react_format,
        )

    # =========================================================================
    # CONVENIENCE METHODS
    # =========================================================================

    def build_complete_prompt(
        self,
        query: str,
        grade: int = 10,
        kb_context: str = "",
        hints_given: int = 0,
        max_hints: int = 3,
        scratchpad: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        include_react: bool = True,
    ) -> BuiltPrompt:
        """Build complete prompt in one call.

        Args:
            query: User query
            grade: Student grade level
            kb_context: Knowledge base context
            hints_given: Number of hints already given
            max_hints: Maximum hints allowed
            scratchpad: ReAct history scratchpad
            tools: Available tools list
            include_react: Whether to include ReAct format

        Returns:
            Complete prompt ready for LLM
        """
        # Check for refusal
        refusal = self.should_refuse(query, kb_context)
        if refusal:
            return BuiltPrompt(
                content=refusal,
                metadata={"type": "refusal", "subject": self.subject},
            )

        # Build config
        config = PromptConfig(
            grade=grade,
            subject=self.subject,
            hints_given=hints_given,
            max_hints=max_hints,
            include_react=include_react,
        )

        # Build system prompt
        system_prompt = self.build_system_prompt(config, kb_context)

        if not include_react:
            return system_prompt

        # Build ReAct prompt
        tool_descriptions = format_tool_descriptions(tools) if tools else ""

        full_content = self.build_react_prompt(
            system_prompt=system_prompt.content,
            query=query,
            scratchpad=scratchpad,
            tool_descriptions=tool_descriptions,
        )

        return BuiltPrompt(
            content=full_content,
            token_count=len(full_content) // 4,
            metadata={
                **system_prompt.metadata,
                "include_react": True,
                "has_scratchpad": bool(scratchpad),
            },
            layers=system_prompt.layers + ["react"],
        )

    def get_grade_prompt(self, grade: int) -> Optional[str]:
        """Get grade-specific prompt for given grade.

        Args:
            grade: Student grade level

        Returns:
            Grade-specific prompt or None
        """
        return self.get_grade_prompts().get(grade)
