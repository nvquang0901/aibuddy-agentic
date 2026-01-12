"""Shared models for ReAct agent pattern.

Provides Pydantic models for actions and observations used across all ReAct agents.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class AgentAction(BaseModel):
    """Represents an action to be executed by the agent.

    Attributes:
        tool_name: Name of the tool to execute.
        tool_input: Input parameters for the tool.
        raw_output: Raw LLM output that generated this action.
    """

    tool_name: str
    tool_input: dict = Field(default_factory=dict)
    raw_output: str = ""


class AgentObservation(BaseModel):
    """Represents an observation from tool execution.

    Attributes:
        tool_name: Name of the tool that was executed.
        result: The result returned by the tool.
        error: Error message if execution failed.
        blocked_by: Guardrail that blocked the execution.
        suggestion: Suggestion for how to proceed after being blocked.
        execution_time_ms: Time taken to execute the tool in milliseconds.
    """

    tool_name: str
    result: Any = None
    error: Optional[str] = None
    blocked_by: Optional[str] = None
    suggestion: Optional[str] = None
    execution_time_ms: float = 0.0

    @property
    def is_success(self) -> bool:
        """Check if the observation represents a successful execution."""
        return self.error is None and self.blocked_by is None

    @property
    def is_blocked(self) -> bool:
        """Check if the execution was blocked by guardrails."""
        return self.blocked_by is not None
