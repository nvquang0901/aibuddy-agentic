"""Hint policy guardrail for enforcing hint limits."""

import logging
from typing import Any, Dict, Optional

from guardrails.action_base import ActionGuardrailResult, BaseActionGuardrail

logger = logging.getLogger(__name__)


# Default max hints by difficulty level
DEFAULT_MAX_HINTS = {
    "easy": 2,
    "medium": 3,
    "hard": 4,
}


class HintPolicyGuardrail(BaseActionGuardrail):
    """Guardrail that enforces hint limits per question.

    Ensures students don't receive unlimited hints, encouraging
    independent thinking and problem-solving.

    Attributes:
        name: "hint_policy"
        enabled: Whether this guardrail is active
        max_hints_by_difficulty: Max hints allowed per difficulty level
    """

    _name: str = "hint_policy"

    def __init__(
        self,
        enabled: bool = True,
        max_hints_by_difficulty: Optional[Dict[str, int]] = None,
        default_max_hints: int = 3,
    ):
        """Initialize hint policy guardrail.

        Args:
            enabled: Whether to enforce hint limits
            max_hints_by_difficulty: Custom max hints per difficulty
            default_max_hints: Default max hints if difficulty not specified
        """
        self.enabled = enabled
        self.max_hints_by_difficulty = max_hints_by_difficulty or DEFAULT_MAX_HINTS
        self.default_max_hints = default_max_hints

    def get_max_hints(self, difficulty: Optional[str]) -> int:
        """Get max hints for a difficulty level.

        Args:
            difficulty: Difficulty level (easy, medium, hard) or None

        Returns:
            Maximum number of hints allowed
        """
        if difficulty and difficulty.lower() in self.max_hints_by_difficulty:
            return self.max_hints_by_difficulty[difficulty.lower()]
        return self.default_max_hints

    async def check(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> ActionGuardrailResult:
        """Check if hint request should be allowed.

        Args:
            state: Agent state containing:
                - metadata.is_hint_request: bool
                - hints_given: int
                - max_hints: int (optional, overrides difficulty-based)
                - difficulty: str (optional)
            action: The proposed action (not used directly)

        Returns:
            ActionGuardrailResult allowing or blocking the hint
        """
        # Skip if disabled
        if not self.enabled:
            return ActionGuardrailResult.allow()

        # Check if this is a hint request
        metadata = state.get("metadata", {})
        is_hint_request = metadata.get("is_hint_request", False)

        if not is_hint_request:
            # Not a hint request, allow
            return ActionGuardrailResult.allow()

        # Get hint counts
        hints_given = state.get("hints_given", 0)

        # Get max hints - either explicit or by difficulty
        if "max_hints" in state:
            max_hints = state["max_hints"]
        else:
            difficulty = state.get("difficulty")
            max_hints = self.get_max_hints(difficulty)

        # Check limit
        if hints_given >= max_hints:
            logger.info(
                f"Hint policy blocked: {hints_given}/{max_hints} hints used"
            )
            return ActionGuardrailResult.block(
                message=f"Đã đạt giới hạn gợi ý ({hints_given}/{max_hints}). "
                        "Hãy thử tự giải quyết vấn đề trước.",
                guardrail_name=self.name,
                alternative="Khuyến khích học sinh tự giải quyết bằng cách "
                           "gợi mở hướng suy nghĩ thay vì cho thêm gợi ý.",
                hints_given=hints_given,
                max_hints=max_hints
            )

        return ActionGuardrailResult.allow()
