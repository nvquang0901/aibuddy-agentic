"""Base agent class and configuration.

Provides the foundation for building AI agents with:
- BaseAgent: Abstract class defining the agent interface
- AgentConfig: Configuration for agent behavior
- AgentCapability: Enumeration of agent capabilities
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, List, Optional

from pydantic_settings import BaseSettings


class AgentCapability(str, Enum):
    """Agent capabilities for routing and metadata."""

    CHAT = "chat"
    TOOL_USE = "tool_use"
    RAG = "rag"
    CODE = "code"
    ANALYSIS = "analysis"
    TEACHING = "teaching"
    RESEARCH = "research"
    WRITING = "writing"
    MATH = "math"
    SCIENCE = "science"
    LANGUAGE = "language"


class AgentConfig(BaseSettings):
    """Base configuration for agents.

    Can be extended by specific agent configurations.
    Supports environment variable overrides with AGENT_ prefix.

    Example:
        class MyAgentConfig(AgentConfig):
            custom_setting: str = "default"

            class Config:
                env_prefix = "MY_AGENT_"
    """

    # Basic info
    name: str = "base-agent"
    version: str = "0.1.0"
    description: str = ""

    # Capabilities
    capabilities: List[str] = field(default_factory=list)

    # LLM settings
    # Note: These are fallback defaults. Actual values should come from:
    # - Environment variables (LLM_MODEL, LLM_MAX_TOKENS, etc.)
    # - Agent-specific config (HTLTAgentConfig, VHNTAgentConfig, etc.)
    # - LLMCore config (recommended_max_tokens based on model)
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 2048  # Conservative default, override via config or let LLMCore decide

    # Agent behavior
    max_iterations: int = 10
    thinking_enabled: bool = True

    # Tools
    allowed_tools: List[str] = field(default_factory=list)

    class Config:
        env_prefix = "AGENT_"
        extra = "allow"


@dataclass
class AgentMetadata:
    """Metadata about an agent for registration and routing."""

    name: str
    version: str
    description: str
    capabilities: List[str]
    allowed_tools: List[str]
    system_prompt_preview: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "capabilities": self.capabilities,
            "allowed_tools": self.allowed_tools,
            "system_prompt_preview": self.system_prompt_preview,
        }


class BaseAgent(ABC):
    """Abstract base class for all agents.

    Provides the standard interface that all agents should implement.
    Handles initialization, shutdown, and message processing.

    Example:
        class MyAgent(BaseAgent):
            async def _setup(self):
                # Initialize resources
                pass

            async def _teardown(self):
                # Cleanup resources
                pass

            def get_system_prompt(self) -> str:
                return "You are a helpful assistant."

            def get_available_tools(self) -> List[str]:
                return ["search", "calculate"]

            async def process(self, message, context=None, session_id=None):
                # Process message and yield responses
                yield "Hello!"
    """

    def __init__(
        self,
        config: AgentConfig,
        llm: Any = None,
        mcp_client: Any = None,
        database: Any = None,
        memory_manager: Any = None,
    ):
        """Initialize agent.

        Args:
            config: Agent configuration
            llm: LLM instance
            mcp_client: MCP client for tools
            database: Database connection
            memory_manager: Memory manager instance
        """
        self.config = config
        self.llm = llm
        self.mcp_client = mcp_client
        self.database = database
        self.memory = memory_manager
        self._initialized = False

    @property
    def name(self) -> str:
        """Get agent name."""
        return self.config.name

    @property
    def capabilities(self) -> List[str]:
        """Get agent capabilities."""
        return self.config.capabilities

    async def initialize(self) -> None:
        """Initialize agent resources."""
        if self._initialized:
            return

        await self._setup()
        self._initialized = True

    async def shutdown(self) -> None:
        """Shutdown agent resources."""
        if not self._initialized:
            return

        await self._teardown()
        self._initialized = False

    @abstractmethod
    async def _setup(self) -> None:
        """Setup agent-specific resources. Override in subclass."""
        pass

    @abstractmethod
    async def _teardown(self) -> None:
        """Teardown agent-specific resources. Override in subclass."""
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the agent's system prompt.

        Returns:
            System prompt string
        """
        pass

    @abstractmethod
    def get_available_tools(self) -> List[str]:
        """Get list of tools this agent can use.

        Returns:
            List of tool names
        """
        pass

    @abstractmethod
    async def process(
        self,
        message: str,
        context: Optional[dict] = None,
        session_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Process a message and yield responses.

        Args:
            message: User message
            context: Additional context
            session_id: Session identifier

        Yields:
            Response chunks
        """
        pass

    async def can_handle(
        self,
        message: str,
        context: Optional[dict] = None,
    ) -> float:
        """Check if this agent can handle a message.

        Args:
            message: User message
            context: Additional context

        Returns:
            Confidence score (0.0 to 1.0)
        """
        # Default implementation - override in subclasses
        return 0.5

    def get_metadata(self) -> AgentMetadata:
        """Get agent metadata for registration."""
        return AgentMetadata(
            name=self.config.name,
            version=self.config.version,
            description=self.config.description,
            capabilities=self.config.capabilities,
            allowed_tools=self.get_available_tools(),
            system_prompt_preview=self.get_system_prompt()[:200] + "...",
        )
