"""Context management module.

Provides intelligent context management for agent conversations:
- Token counting and limit enforcement
- Sliding window with smart truncation
- Conversation summarization to preserve context
- History truncation for agent loops
"""

from agent_commons.core.context.config import ContextConfig
from agent_commons.core.context.counter import TokenCounter
from agent_commons.core.context.window import SlidingWindow, Message
from agent_commons.core.context.summarizer import (
    ConversationSummarizer,
    ContextSummaryManager,
)
from agent_commons.core.context.manager import ContextManager
from agent_commons.core.context.truncator import HistoryTruncator

__all__ = [
    # Config
    "ContextConfig",
    # Counter
    "TokenCounter",
    # Window
    "SlidingWindow",
    "Message",
    # Summarizer
    "ConversationSummarizer",
    "ContextSummaryManager",
    # Manager
    "ContextManager",
    # Truncator
    "HistoryTruncator",
]
