"""Base classes for action guardrails in ReAct loop."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, runtime_checkable


@dataclass
class ActionGuardrailResult:
    """Result from an action guardrail check.

    Attributes:
        allowed: Whether the action is permitted
        message: Reason if blocked
        alternative: Suggested alternative action
        guardrail_name: Name of the guardrail that blocked
        metadata: Additional metadata from the check
    """
    allowed: bool = True
    message: Optional[str] = None
    alternative: Optional[str] = None
    guardrail_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def allow(cls) -> "ActionGuardrailResult":
        """Create an allow result."""
        return cls(allowed=True)

    @classmethod
    def block(
        cls,
        message: str,
        guardrail_name: str,
        alternative: Optional[str] = None,
        **metadata: Any
    ) -> "ActionGuardrailResult":
        """Create a block result."""
        return cls(
            allowed=False,
            message=message,
            guardrail_name=guardrail_name,
            alternative=alternative,
            metadata=metadata
        )


@runtime_checkable
class ActionGuardrail(Protocol):
    """Protocol for action guardrails in ReAct loop.

    Action guardrails check whether a proposed action (tool call)
    should be allowed to execute based on the current state and
    configured policies.
    """

    @property
    def name(self) -> str:
        """Name of this guardrail."""
        ...

    async def check(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> ActionGuardrailResult:
        """Check if an action should be allowed.

        Args:
            state: Current agent state containing context like hints_given,
                   max_hints, kb_search_remaining, metadata, etc.
            action: Proposed action dict with tool_name, tool_args, etc.

        Returns:
            ActionGuardrailResult indicating if action is allowed
        """
        ...


class BaseActionGuardrail:
    """Base implementation for action guardrails.

    Provides common functionality like logging and config handling.
    """

    _name: str = "base"

    @property
    def name(self) -> str:
        """Name of this guardrail."""
        return self._name

    async def check(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> ActionGuardrailResult:
        """Check if an action should be allowed.

        Subclasses should override this method.
        """
        return ActionGuardrailResult.allow()
