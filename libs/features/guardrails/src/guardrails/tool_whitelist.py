"""Tool whitelist guardrail for restricting allowed tools."""

import logging
from typing import Any, Dict, List, Optional

from guardrails.action_base import ActionGuardrailResult, BaseActionGuardrail

logger = logging.getLogger(__name__)


# Default allowed tools for educational agents
DEFAULT_ALLOWED_TOOLS = [
    "kb_search",
    "calculate",
    "respond",
]


class ToolWhitelistGuardrail(BaseActionGuardrail):
    """Guardrail that restricts tools to a whitelist.

    Ensures agents can only use approved capabilities,
    preventing unauthorized tool usage.

    Attributes:
        name: "tool_whitelist"
        allowed_tools: Set of permitted tool names
    """

    _name: str = "tool_whitelist"

    def __init__(
        self,
        allowed_tools: Optional[List[str]] = None,
        enabled: bool = True,
    ):
        """Initialize tool whitelist guardrail.

        Args:
            allowed_tools: List of allowed tool names
            enabled: Whether this guardrail is active
        """
        self.allowed_tools = set(allowed_tools or DEFAULT_ALLOWED_TOOLS)
        self.enabled = enabled

    def add_tool(self, tool_name: str) -> None:
        """Add a tool to the whitelist.

        Args:
            tool_name: Name of tool to allow
        """
        self.allowed_tools.add(tool_name)

    def remove_tool(self, tool_name: str) -> None:
        """Remove a tool from the whitelist.

        Args:
            tool_name: Name of tool to disallow
        """
        self.allowed_tools.discard(tool_name)

    def is_allowed(self, tool_name: str) -> bool:
        """Check if a tool is in the whitelist.

        Args:
            tool_name: Name of tool to check

        Returns:
            True if tool is allowed
        """
        return tool_name in self.allowed_tools

    async def check(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> ActionGuardrailResult:
        """Check if tool usage should be allowed.

        Args:
            state: Agent state (not used)
            action: Proposed action containing:
                - tool_name: str - Name of tool being called

        Returns:
            ActionGuardrailResult allowing or blocking the tool
        """
        # Skip if disabled
        if not self.enabled:
            return ActionGuardrailResult.allow()

        # Get tool name from action
        tool_name = action.get("tool_name", "")

        if not tool_name:
            # No tool specified, allow (might be a respond action)
            return ActionGuardrailResult.allow()

        # Check whitelist
        if tool_name not in self.allowed_tools:
            logger.warning(
                f"Tool '{tool_name}' blocked by whitelist. "
                f"Allowed: {self.allowed_tools}"
            )
            return ActionGuardrailResult.block(
                message=f"Tool '{tool_name}' không được phép sử dụng.",
                guardrail_name=self.name,
                alternative=f"Sử dụng một trong các tool được phép: "
                           f"{', '.join(sorted(self.allowed_tools))}",
                requested_tool=tool_name,
                allowed_tools=list(self.allowed_tools)
            )

        return ActionGuardrailResult.allow()
