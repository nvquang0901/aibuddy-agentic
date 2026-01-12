"""Context manager - main orchestrator."""

import logging
from typing import List, Optional, Dict, Any

from agent_commons.core.context.config import ContextConfig
from agent_commons.core.context.counter import TokenCounter
from agent_commons.core.context.window import SlidingWindow, Message
from agent_commons.core.context.summarizer import ConversationSummarizer, ContextSummaryManager

logger = logging.getLogger(__name__)


class ContextManager:
    """Main context manager for conversation handling."""

    def __init__(self, config: Optional[ContextConfig] = None):
        """Initialize context manager.

        Args:
            config: Context configuration
        """
        self.config = config or ContextConfig()
        self._counter = TokenCounter(self.config.model_name)
        self._window = SlidingWindow(self.config)
        self._summary_manager = ContextSummaryManager(
            ConversationSummarizer(max_tokens=self.config.summary_max_tokens)
        )

        # Protected content
        self._system_prompt: Optional[str] = None
        self._tool_definitions: Optional[str] = None

    def set_system_prompt(self, prompt: str) -> None:
        """Set protected system prompt.

        Args:
            prompt: System prompt text
        """
        self._system_prompt = prompt
        if self.config.protect_system_prompt:
            # Add as protected message
            self._window.add_message("system", prompt, protected=True)

    def set_tool_definitions(self, definitions: str) -> None:
        """Set protected tool definitions.

        Args:
            definitions: Tool definitions text
        """
        self._tool_definitions = definitions
        if self.config.protect_tool_definitions:
            self._window.add_message("system", definitions, protected=True)

    def add_user_message(self, content: str) -> None:
        """Add user message.

        Args:
            content: Message content
        """
        protected = self.config.protect_latest_query
        self._window.add_message("user", content, protected=protected)

    def add_assistant_message(self, content: str) -> None:
        """Add assistant message.

        Args:
            content: Message content
        """
        self._window.add_message("assistant", content)

    def add_tool_message(self, content: str, tool_name: str = "") -> None:
        """Add tool result message.

        Args:
            content: Tool result content
            tool_name: Name of tool
        """
        formatted = f"[{tool_name}]\n{content}" if tool_name else content
        self._window.add_message("tool", formatted)

    def get_context_messages(self) -> List[dict]:
        """Get messages for LLM context.

        Returns:
            List of message dicts
        """
        return self._window.get_messages()

    def get_context_tokens(self) -> int:
        """Get current context token count.

        Returns:
            Token count
        """
        return self._window.get_total_tokens()

    def needs_truncation(self) -> bool:
        """Check if context needs truncation.

        Returns:
            True if truncation needed
        """
        return self._window.needs_truncation()

    async def truncate_with_summary(self) -> int:
        """Truncate context with summarization.

        Returns:
            Number of messages removed
        """
        if not self.config.enable_summarization:
            return self._window.truncate()

        # Get messages before truncation
        old_messages = self._window.get_messages()

        # Truncate
        removed = self._window.truncate()

        if removed > 0 and self.config.enable_summarization:
            # Get truncated messages
            new_messages = self._window.get_messages()
            truncated = [m for m in old_messages if m not in new_messages]

            # Update summary
            if truncated:
                summary = await self._summary_manager.update_summary(
                    truncated,
                    self._window._summary,
                )
                self._window.set_summary(summary)

        return removed

    def get_stats(self) -> Dict[str, Any]:
        """Get context statistics.

        Returns:
            Dict with context stats
        """
        return {
            "message_count": self._window.message_count,
            "total_tokens": self._window.get_total_tokens(),
            "max_tokens": self.config.max_context_tokens,
            "utilization": self._window.get_total_tokens() / self.config.max_context_tokens,
            "truncation_count": self._summary_manager.truncation_count,
            "has_summary": self._summary_manager.current_summary is not None,
        }

    def clear(self) -> None:
        """Clear all context."""
        self._window.clear()
        self._summary_manager.clear()
        self._system_prompt = None
        self._tool_definitions = None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text.

        Args:
            text: Text to count

        Returns:
            Token count
        """
        return self._counter.count(text)
