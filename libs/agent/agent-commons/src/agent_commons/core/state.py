"""Agent state management.

Provides state tracking for agent execution including:
- AgentState: Complete execution state
- Message: Conversation messages
- ToolCall: Tool invocations
- ThinkingStep: Reasoning steps
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Message roles in conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    """A message in the conversation."""

    role: MessageRole
    content: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for LLM API."""
        result = {"role": self.role.value}
        if self.content is not None:
            result["content"] = self.content
        if self.name:
            result["name"] = self.name
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        return result


class ToolCall(BaseModel):
    """A tool call made by the agent."""

    id: str
    name: str
    arguments: Dict[str, Any]
    result: Optional[str] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None

    @property
    def is_success(self) -> bool:
        return self.error is None and self.result is not None


class ThinkingStep(BaseModel):
    """A thinking step in the agent's reasoning (ReAct pattern)."""

    step: int
    thought: str
    action: Optional[str] = None
    observation: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


@dataclass
class AgentState:
    """State of an agent during execution.

    Tracks all aspects of agent execution including:
    - Conversation history
    - Tool calls and results
    - Thinking/reasoning steps
    - Execution metrics

    Example:
        state = AgentState(
            session_id="session-123",
            agent_name="my-agent",
        )

        state.add_user_message("Hello!")
        state.add_thinking_step("User greeted me, I should respond")
        state.add_assistant_message("Hi there!")

        if state.should_continue():
            # Continue processing
            pass
    """

    # Session info
    session_id: str
    agent_name: str

    # Conversation
    messages: List[Message] = field(default_factory=list)

    # Current iteration
    iteration: int = 0
    max_iterations: int = 10

    # Tool calls
    tool_calls: List[ToolCall] = field(default_factory=list)
    pending_tool_calls: List[ToolCall] = field(default_factory=list)

    # Thinking/Reasoning
    thinking_steps: List[ThinkingStep] = field(default_factory=list)
    current_thought: Optional[str] = None

    # Context
    context: Dict[str, Any] = field(default_factory=dict)

    # Status
    is_complete: bool = False
    error: Optional[str] = None

    # Metrics
    start_time: datetime = field(default_factory=datetime.utcnow)
    total_tokens: int = 0

    # ============================================
    # Message Methods
    # ============================================

    def add_message(self, role: MessageRole, content: str, **kwargs) -> None:
        """Add a message to the conversation."""
        self.messages.append(Message(role=role, content=content, **kwargs))

    def add_user_message(self, content: str, **kwargs) -> None:
        """Add a user message."""
        self.add_message(MessageRole.USER, content, **kwargs)

    def add_assistant_message(self, content: str, **kwargs) -> None:
        """Add an assistant message."""
        self.add_message(MessageRole.ASSISTANT, content, **kwargs)

    def add_assistant_message_with_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> None:
        """Add an assistant message with tool calls (for OpenAI function calling)."""
        self.messages.append(Message(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=tool_calls,
        ))

    def add_system_message(self, content: str, **kwargs) -> None:
        """Add a system message."""
        self.add_message(MessageRole.SYSTEM, content, **kwargs)

    def add_tool_result(self, tool_call_id: str, result: str) -> None:
        """Add a tool result message."""
        self.add_message(
            MessageRole.TOOL,
            result,
            tool_call_id=tool_call_id,
        )

    # ============================================
    # Thinking Methods
    # ============================================

    def add_thinking_step(
        self,
        thought: str,
        action: Optional[str] = None,
        observation: Optional[str] = None,
    ) -> None:
        """Add a thinking step."""
        step = ThinkingStep(
            step=len(self.thinking_steps) + 1,
            thought=thought,
            action=action,
            observation=observation,
        )
        self.thinking_steps.append(step)
        self.current_thought = thought

    # ============================================
    # Control Methods
    # ============================================

    def should_continue(self) -> bool:
        """Check if agent should continue processing."""
        if self.is_complete:
            return False
        if self.error:
            return False
        if self.iteration >= self.max_iterations:
            return False
        return True

    def complete(self) -> None:
        """Mark execution as complete."""
        self.is_complete = True

    def fail(self, error: str) -> None:
        """Mark execution as failed."""
        self.error = error

    # ============================================
    # Conversion Methods
    # ============================================

    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get conversation history for LLM API."""
        return [msg.to_dict() for msg in self.messages]

    def get_last_n_messages(self, n: int) -> List[Dict[str, str]]:
        """Get last N messages."""
        return [msg.to_dict() for msg in self.messages[-n:]]

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary."""
        return {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "iteration": self.iteration,
            "max_iterations": self.max_iterations,
            "is_complete": self.is_complete,
            "error": self.error,
            "total_tokens": self.total_tokens,
            "message_count": len(self.messages),
            "tool_call_count": len(self.tool_calls),
            "thinking_steps": len(self.thinking_steps),
        }
