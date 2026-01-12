"""KB search limit guardrail for controlling resource usage."""

import logging
from typing import Any, Dict

from guardrails.action_base import ActionGuardrailResult, BaseActionGuardrail

logger = logging.getLogger(__name__)


class KBSearchLimitGuardrail(BaseActionGuardrail):
    """Guardrail that limits KB search calls.

    Prevents excessive knowledge base queries to control
    resource usage and costs.

    Attributes:
        name: "kb_search_limit"
        tool_name: Name of KB search tool to monitor
    """

    _name: str = "kb_search_limit"

    def __init__(
        self,
        tool_name: str = "kb_search",
        enabled: bool = True,
    ):
        """Initialize KB search limit guardrail.

        Args:
            tool_name: Name of the KB search tool action
            enabled: Whether this guardrail is active
        """
        self.tool_name = tool_name
        self.enabled = enabled

    async def check(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> ActionGuardrailResult:
        """Check if KB search should be allowed.

        Args:
            state: Agent state containing:
                - kb_search_remaining: int - Number of searches left
            action: Proposed action containing:
                - tool_name: str - Name of tool being called

        Returns:
            ActionGuardrailResult allowing or blocking the search
        """
        # Skip if disabled
        if not self.enabled:
            return ActionGuardrailResult.allow()

        # Check if this is a KB search action
        action_tool = action.get("tool_name", "")
        if action_tool != self.tool_name:
            # Not a KB search, allow
            return ActionGuardrailResult.allow()

        # Check remaining searches
        kb_search_remaining = state.get("kb_search_remaining", 0)

        if kb_search_remaining <= 0:
            logger.info(
                f"KB search limit reached: {kb_search_remaining} remaining"
            )
            return ActionGuardrailResult.block(
                message="Đã đạt giới hạn tìm kiếm trong knowledge base. "
                        "Hãy sử dụng thông tin đã có để trả lời.",
                guardrail_name=self.name,
                alternative="Sử dụng ngữ cảnh và kết quả tìm kiếm đã có "
                           "để trả lời câu hỏi của học sinh.",
                kb_search_remaining=kb_search_remaining
            )

        return ActionGuardrailResult.allow()
