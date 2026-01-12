"""Context summarization."""

import logging
from typing import List, Optional, Any

logger = logging.getLogger(__name__)


SUMMARIZE_PROMPT = """Summarize the following conversation, preserving key information:

{conversation}

Provide a concise summary (max {max_tokens} tokens) that captures:
- Main topics discussed
- Important facts and decisions
- User's goals and preferences
- Any pending tasks or questions

Summary:"""


class ConversationSummarizer:
    """Summarize conversation history."""

    def __init__(self, llm_core: Optional[Any] = None, max_tokens: int = 500):
        """Initialize summarizer.

        Args:
            llm_core: LLM core instance for summarization
            max_tokens: Maximum tokens for summary
        """
        self.llm_core = llm_core
        self.max_tokens = max_tokens

    async def summarize(self, messages: List[dict]) -> str:
        """Summarize messages.

        Args:
            messages: List of message dicts

        Returns:
            Summary string
        """
        if not messages:
            return ""

        # Format conversation
        conversation = self._format_conversation(messages)

        # If no LLM available, use simple extraction
        if not self.llm_core:
            return self._simple_summarize(messages)

        # Build prompt
        prompt = SUMMARIZE_PROMPT.format(
            conversation=conversation,
            max_tokens=self.max_tokens,
        )

        try:
            from llm_core.models import Message
            response = await self.llm_core.generate([
                Message(role="user", content=prompt)
            ])
            return response.content.strip()

        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return self._simple_summarize(messages)

    def _format_conversation(self, messages: List[dict]) -> str:
        """Format messages for summarization prompt.

        Args:
            messages: List of message dicts

        Returns:
            Formatted conversation string
        """
        lines = []
        for msg in messages:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            # Truncate long messages
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"{role}: {content}")

        return "\n".join(lines)

    def _simple_summarize(self, messages: List[dict]) -> str:
        """Simple extraction-based summarization.

        Args:
            messages: List of message dicts

        Returns:
            Simple summary
        """
        user_messages = [
            m.get("content", "")[:100]
            for m in messages
            if m.get("role") == "user"
        ]

        if not user_messages:
            return "Previous conversation with no specific topics identified."

        topics = user_messages[-3:]  # Last 3 user messages
        return f"Previous topics: {'; '.join(topics)}"


class ContextSummaryManager:
    """Manage context summaries."""

    def __init__(self, summarizer: Optional[ConversationSummarizer] = None):
        """Initialize manager.

        Args:
            summarizer: Summarizer instance
        """
        self._summarizer = summarizer or ConversationSummarizer()
        self._current_summary: Optional[str] = None
        self._truncation_count: int = 0

    async def update_summary(
        self,
        truncated_messages: List[dict],
        existing_summary: Optional[str] = None,
    ) -> str:
        """Update summary with truncated messages.

        Args:
            truncated_messages: Messages that were truncated
            existing_summary: Existing summary to incorporate

        Returns:
            Updated summary
        """
        if existing_summary:
            # Include existing summary in messages to summarize
            messages_to_summarize = [
                {"role": "system", "content": f"[Previous summary]\n{existing_summary}"}
            ] + truncated_messages
        else:
            messages_to_summarize = truncated_messages

        new_summary = await self._summarizer.summarize(messages_to_summarize)
        self._current_summary = new_summary
        self._truncation_count += 1

        return new_summary

    @property
    def current_summary(self) -> Optional[str]:
        """Get current summary."""
        return self._current_summary

    @property
    def truncation_count(self) -> int:
        """Get number of truncations."""
        return self._truncation_count

    def clear(self) -> None:
        """Clear summary state."""
        self._current_summary = None
        self._truncation_count = 0
