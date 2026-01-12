"""
Prompt Composer
Composes prompts from multiple layers using fluent API
"""
import hashlib
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import structlog

from .prompt_library import PromptLibrary, get_prompt_library
from .composed_prompt import ComposedPrompt, PromptLayer, TokenBudget
from .token_manager import TokenManager, get_token_manager

logger = structlog.get_logger(__name__)


class ValidationError(Exception):
    """Raised when prompt composition validation fails"""
    pass


@dataclass
class CacheEntry:
    """Cache entry with TTL"""
    prompt: ComposedPrompt
    created_at: float
    ttl: float = 3600  # 1 hour default

    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl


class PromptComposer:
    """
    Composes prompts from multiple layers using fluent API

    Formula: Final Prompt = BASE + GRADE + SUBJECT + TASK

    Usage:
        composer = PromptComposer()
        prompt = (composer
            .with_grade(9)
            .with_subject("ttnt")
            .with_task("question_answering")
            .with_context({
                "user_query": "Machine learning là gì?",
                "search_results": "...",
                "history": "..."
            })
            .build())
    """

    # Valid values
    VALID_SUBJECTS = ["ttnt", "vhnt", "htlt", "sd", "block"]
    VALID_TASKS = ["question_answering", "quiz_creation", "quiz_evaluation", "qa_bank"]

    # Base prompts - core personality and policies
    DEFAULT_BASE_PROMPTS = ["base/personality.md", "base/policies.md"]

    # Optional base prompts that can be included
    HINT_PROMPTS = [
        "base/hint_policy.md",
        "base/hint_state_tracking.md",
        "base/answer_verification.md",
        "base/numeric_verification.md",
    ]
    EMOTION_PROMPTS = ["base/emotion_response.md"]
    PEDAGOGY_PROMPTS = [
        "base/lesson_summary.md",
        "base/followup_questions.md",
    ]
    # Context hook only for grade 10-12
    CONTEXT_HOOK_PROMPT = "base/context_hook.md"

    def __init__(
        self,
        library: Optional[PromptLibrary] = None,
        token_manager: Optional[TokenManager] = None,
        cache_ttl: float = 3600
    ):
        """
        Initialize PromptComposer

        Args:
            library: PromptLibrary instance (uses global if not provided)
            token_manager: TokenManager instance (uses global if not provided)
            cache_ttl: Cache TTL in seconds
        """
        self.library = library or get_prompt_library()
        self.token_manager = token_manager or get_token_manager()
        self.cache_ttl = cache_ttl

        # Cache
        self._cache: Dict[str, CacheEntry] = {}

        # Internal state (reset after each build)
        self._reset_state()

    def _reset_state(self):
        """Reset internal composition state"""
        self._base_prompts: List[str] = list(self.DEFAULT_BASE_PROMPTS)
        self._grade: Optional[int] = None
        self._subject: Optional[str] = None
        self._task: Optional[str] = None
        self._context: Dict[str, Any] = {}
        self._include_hints: bool = True
        self._include_emotions: bool = True
        self._include_pedagogy: bool = True
        self._include_context_hook: bool = True  # Only applied for grade 10-12

    def with_base(self, prompts: List[str]) -> "PromptComposer":
        """
        Set base prompts

        Args:
            prompts: List of base prompt paths

        Returns:
            self for chaining
        """
        self._base_prompts = prompts
        return self

    def with_grade(self, grade: int) -> "PromptComposer":
        """
        Set grade level

        Args:
            grade: Grade level (1-12)

        Returns:
            self for chaining

        Raises:
            ValidationError: If grade is invalid
        """
        if not 1 <= grade <= 12:
            raise ValidationError(f"Grade must be between 1 and 12, got {grade}")

        self._grade = grade
        return self

    def with_subject(self, subject: str) -> "PromptComposer":
        """
        Set subject

        Args:
            subject: Subject code (ttnt, vhnt, htlt, sd, block)

        Returns:
            self for chaining

        Raises:
            ValidationError: If subject is invalid
        """
        subject_lower = subject.lower()
        if subject_lower not in self.VALID_SUBJECTS:
            raise ValidationError(
                f"Invalid subject '{subject}'. Valid: {', '.join(self.VALID_SUBJECTS)}"
            )

        self._subject = subject_lower
        return self

    def with_task(self, task: str) -> "PromptComposer":
        """
        Set task type

        Args:
            task: Task type (question_answering, quiz_creation, quiz_evaluation)

        Returns:
            self for chaining

        Raises:
            ValidationError: If task is invalid
        """
        task_lower = task.lower()
        if task_lower not in self.VALID_TASKS:
            raise ValidationError(
                f"Invalid task '{task}'. Valid: {', '.join(self.VALID_TASKS)}"
            )

        self._task = task_lower
        return self

    def with_context(self, context: Dict[str, Any]) -> "PromptComposer":
        """
        Set context variables for template rendering

        Args:
            context: Dictionary of variables (user_query, search_results, history, etc.)

        Returns:
            self for chaining
        """
        self._context.update(context)
        return self

    def with_hints(self, include: bool = True) -> "PromptComposer":
        """Enable/disable hint policy inclusion"""
        self._include_hints = include
        return self

    def with_emotions(self, include: bool = True) -> "PromptComposer":
        """Enable/disable emotion response inclusion"""
        self._include_emotions = include
        return self

    def with_pedagogy(self, include: bool = True) -> "PromptComposer":
        """Enable/disable pedagogy prompts (lesson summary, followup questions)"""
        self._include_pedagogy = include
        return self

    def with_context_hook(self, include: bool = True) -> "PromptComposer":
        """Enable/disable context hook (only applies to grade 10-12)"""
        self._include_context_hook = include
        return self

    def build(self) -> ComposedPrompt:
        """
        Build the composed prompt

        Returns:
            ComposedPrompt with all layers combined

        Raises:
            ValidationError: If required fields are missing
        """
        # Validate required fields
        self._validate()

        # Check cache
        cache_key = self._get_cache_key()
        if cache_key in self._cache:
            entry = self._cache[cache_key]
            if not entry.is_expired():
                logger.debug("cache_hit", key=cache_key[:16])
                # Apply context to cached prompt
                return self._apply_context(entry.prompt)

        # Build layers
        layers: List[PromptLayer] = []
        content_parts: List[str] = []

        # 1. BASE prompts
        base_content = self._build_base_layer()
        base_tokens = self.token_manager.count_tokens(base_content)
        layers.append(PromptLayer(
            name="base",
            content=base_content,
            token_count=base_tokens,
            source_path=", ".join(self._base_prompts)
        ))
        content_parts.append(base_content)

        # 2. GRADE prompt
        grade_content = self._build_grade_layer()
        grade_tokens = self.token_manager.count_tokens(grade_content)
        layers.append(PromptLayer(
            name="grade",
            content=grade_content,
            token_count=grade_tokens,
            source_path=self._get_grade_file()
        ))
        content_parts.append(grade_content)

        # 3. SUBJECT prompt
        subject_content = self._build_subject_layer()
        subject_tokens = self.token_manager.count_tokens(subject_content)
        layers.append(PromptLayer(
            name="subject",
            content=subject_content,
            token_count=subject_tokens,
            source_path=f"subject/{self._subject}.md"
        ))
        content_parts.append(subject_content)

        # 4. TASK prompt
        task_content = self._build_task_layer()
        task_tokens = self.token_manager.count_tokens(task_content)
        layers.append(PromptLayer(
            name="task",
            content=task_content,
            token_count=task_tokens,
            source_path=f"task/{self._task}.md"
        ))
        content_parts.append(task_content)

        # Combine content
        full_content = "\n\n---\n\n".join(content_parts)
        total_tokens = self.token_manager.count_tokens(full_content)

        # Create prompt
        prompt = ComposedPrompt(
            content=full_content,
            token_count=total_tokens,
            layers=layers,
            variables_used={},
            metadata={
                "grade": self._grade,
                "subject": self._subject,
                "task": self._task,
                "cache_key": cache_key
            }
        )

        # Cache (without context applied)
        self._cache[cache_key] = CacheEntry(
            prompt=prompt,
            created_at=time.time(),
            ttl=self.cache_ttl
        )

        # Apply context and return
        result = self._apply_context(prompt)

        # Reset state for next composition
        self._reset_state()

        logger.info(
            "prompt_composed",
            grade=prompt.metadata["grade"],
            subject=prompt.metadata["subject"],
            task=prompt.metadata["task"],
            token_count=result.token_count
        )

        return result

    def _validate(self):
        """Validate composition state"""
        errors = []

        if self._grade is None:
            errors.append("Grade is required (use .with_grade())")
        if self._subject is None:
            errors.append("Subject is required (use .with_subject())")
        if self._task is None:
            errors.append("Task is required (use .with_task())")

        if errors:
            raise ValidationError("Validation failed:\n" + "\n".join(errors))

    def _get_cache_key(self) -> str:
        """Generate cache key from composition state"""
        key_data = f"{self._grade}:{self._subject}:{self._task}:{sorted(self._base_prompts)}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def _get_grade_file(self) -> str:
        """Get appropriate grade file path"""
        if self._grade <= 3:
            return "grade/grade_1_3.md"
        elif self._grade <= 9:
            return "grade/grade_4_9.md"
        else:
            return "grade/grade_10_12.md"

    def _build_base_layer(self) -> str:
        """Build base prompt layer"""
        parts = []

        # Load core base prompts (personality, policies)
        for prompt_path in self._base_prompts:
            try:
                content = self.library.load(prompt_path)
                parts.append(content)
            except FileNotFoundError:
                logger.warning("base_prompt_not_found", path=prompt_path)

        # Include hint-related prompts (hint policy, state tracking, verification)
        if self._include_hints:
            for hint_prompt in self.HINT_PROMPTS:
                try:
                    content = self.library.load(hint_prompt)
                    parts.append(content)
                except FileNotFoundError:
                    logger.debug("optional_prompt_not_found", path=hint_prompt)

        # Include emotion response prompts
        if self._include_emotions:
            for emotion_prompt in self.EMOTION_PROMPTS:
                try:
                    content = self.library.load(emotion_prompt)
                    parts.append(content)
                except FileNotFoundError:
                    logger.debug("optional_prompt_not_found", path=emotion_prompt)

        # Include pedagogy prompts (lesson summary, followup questions)
        if self._include_pedagogy:
            for pedagogy_prompt in self.PEDAGOGY_PROMPTS:
                try:
                    content = self.library.load(pedagogy_prompt)
                    parts.append(content)
                except FileNotFoundError:
                    logger.debug("optional_prompt_not_found", path=pedagogy_prompt)

        # Include context hook for grade 10-12 only
        if self._include_context_hook and self._grade and self._grade >= 10:
            try:
                content = self.library.load(self.CONTEXT_HOOK_PROMPT)
                parts.append(content)
            except FileNotFoundError:
                logger.debug("optional_prompt_not_found", path=self.CONTEXT_HOOK_PROMPT)

        return "\n\n".join(parts)

    def _build_grade_layer(self) -> str:
        """Build grade prompt layer"""
        grade_file = self._get_grade_file()
        return self.library.load(grade_file)

    def _build_subject_layer(self) -> str:
        """Build subject prompt layer"""
        return self.library.load(f"subject/{self._subject}.md")

    def _build_task_layer(self) -> str:
        """Build task prompt layer"""
        return self.library.load(f"task/{self._task}.md")

    def _apply_context(self, prompt: ComposedPrompt) -> ComposedPrompt:
        """Apply context variables to prompt"""
        content = prompt.content

        for key, value in self._context.items():
            placeholder = "{" + key + "}"
            content = content.replace(placeholder, str(value))

        new_token_count = self.token_manager.count_tokens(content)

        return ComposedPrompt(
            content=content,
            token_count=new_token_count,
            layers=prompt.layers,
            variables_used=dict(self._context),
            metadata=prompt.metadata
        )

    def reset(self) -> "PromptComposer":
        """Reset state for new composition"""
        self._reset_state()
        return self

    def clone(self) -> "PromptComposer":
        """Create a copy of the composer with current state"""
        new_composer = PromptComposer(
            library=self.library,
            token_manager=self.token_manager,
            cache_ttl=self.cache_ttl
        )
        new_composer._base_prompts = list(self._base_prompts)
        new_composer._grade = self._grade
        new_composer._subject = self._subject
        new_composer._task = self._task
        new_composer._context = dict(self._context)
        new_composer._include_hints = self._include_hints
        new_composer._include_emotions = self._include_emotions
        new_composer._include_pedagogy = self._include_pedagogy
        new_composer._include_context_hook = self._include_context_hook
        return new_composer

    def clear_cache(self):
        """Clear the composition cache"""
        self._cache.clear()
        logger.info("cache_cleared")


# Global instance
_composer: Optional[PromptComposer] = None


def get_prompt_composer() -> PromptComposer:
    """Get or create global PromptComposer instance"""
    global _composer

    if _composer is None:
        _composer = PromptComposer()

    return _composer


def compose_prompt(
    grade: int,
    subject: str,
    task: str,
    context: Dict[str, Any] = None
) -> ComposedPrompt:
    """
    Convenience function to compose a prompt

    Args:
        grade: Grade level (1-12)
        subject: Subject code
        task: Task type
        context: Context variables

    Returns:
        ComposedPrompt
    """
    composer = get_prompt_composer()

    builder = composer.with_grade(grade).with_subject(subject).with_task(task)

    if context:
        builder = builder.with_context(context)

    return builder.build()
