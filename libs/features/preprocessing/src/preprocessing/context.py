"""
Context Composer
Composes context for injection into LLM prompts
"""
from typing import List, Dict, Any, Optional

from .kb.formatter import format_search_results


class ContextComposer:
    """
    Composes context from preprocessing results.

    Creates formatted context string for LLM prompt injection.
    """

    def __init__(
        self,
        max_kb_results: int = 5,
        max_context_length: int = 4000,
    ):
        """
        Initialize context composer.

        Args:
            max_kb_results: Maximum KB results to include
            max_context_length: Maximum context string length
        """
        self.max_kb_results = max_kb_results
        self.max_context_length = max_context_length

    def compose(
        self,
        kb_results: List[Dict[str, Any]],
        intent: Optional[str] = None,
        hints_given: int = 0,
        max_hints: int = 3,
        subject: Optional[str] = None,
        grade: Optional[int] = None,
        additional_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Compose full context string.

        Args:
            kb_results: KB search results
            intent: Detected intent
            hints_given: Number of hints given
            max_hints: Maximum hints allowed
            subject: Subject code
            grade: Student grade
            additional_context: Any additional context

        Returns:
            Formatted context string
        """
        parts = []

        # Add KB results
        if kb_results:
            kb_text = format_search_results(
                kb_results,
                max_results=self.max_kb_results,
                include_header=True,
            )
            if kb_text:
                parts.append(kb_text)

        # Add hint status
        hint_info = self._format_hint_status(hints_given, max_hints)
        if hint_info:
            parts.append(hint_info)

        # Add student info
        student_info = self._format_student_info(grade, subject)
        if student_info:
            parts.append(student_info)

        # Add additional context
        if additional_context:
            for key, value in additional_context.items():
                parts.append(f"{key}: {value}")

        # Combine and truncate if needed
        context = "\n\n".join(parts)

        if len(context) > self.max_context_length:
            context = context[:self.max_context_length] + "\n[Context truncated...]"

        return context

    def _format_hint_status(self, hints_given: int, max_hints: int) -> str:
        """Format hint status section."""
        if max_hints <= 0:
            return ""

        remaining = max(0, max_hints - hints_given)
        return f"### Hint Status\n- Hints used: {hints_given}/{max_hints}\n- Hints remaining: {remaining}"

    def _format_student_info(
        self,
        grade: Optional[int],
        subject: Optional[str],
    ) -> str:
        """Format student information section."""
        if not grade and not subject:
            return ""

        parts = ["### Student Information"]
        if grade:
            parts.append(f"- Grade: {grade}")
        if subject:
            parts.append(f"- Subject: {subject}")

        return "\n".join(parts)

    def compose_minimal(self, kb_results: List[Dict[str, Any]]) -> str:
        """
        Compose minimal context with just KB results.

        Args:
            kb_results: KB search results

        Returns:
            Minimal context string
        """
        return format_search_results(
            kb_results,
            max_results=self.max_kb_results,
            include_header=True,
        )
