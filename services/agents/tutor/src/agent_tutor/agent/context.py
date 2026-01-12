"""Agent context for dependency injection."""

from dataclasses import dataclass
from typing import Any, Optional

# Import centralized protocols from agent-commons
from agent_commons.core.protocols import (
    LLMCoreProtocol,
    MCPClientProtocol,
    MemoryManagerProtocol,
    PreprocessorProtocol,
    KnowledgeGraphProtocol,
)


@dataclass
class AgentContext:
    """Context object holding all agent dependencies.

    This replaces global module-level variables and enables:
    - Proper dependency injection
    - Thread-safe operation
    - Multiple agent instances with different configs
    - Easier testing with mock dependencies
    """

    llm_core: Optional[LLMCoreProtocol] = None
    mcp_client: Optional[MCPClientProtocol] = None
    config: Optional[Any] = None  # AgentLoopConfig
    fallback_handler: Optional[Any] = None  # FallbackHandler

    def validate(self) -> None:
        """Validate that required dependencies are set.

        Raises:
            ValueError: If required dependencies are missing
        """
        if self.llm_core is None:
            raise ValueError("LLM core is required but not configured")

    @property
    def is_ready(self) -> bool:
        """Check if context has minimum required dependencies."""
        return self.llm_core is not None
