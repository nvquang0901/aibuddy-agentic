"""Guardrail chain for composing multiple action guardrails."""

import logging
from typing import Any, Dict, List, Optional

from guardrails.action_base import (
    ActionGuardrail,
    ActionGuardrailResult,
    BaseActionGuardrail,
)

logger = logging.getLogger(__name__)


class ActionGuardrailChain:
    """Chain of guardrails that are checked in sequence.

    Runs all guardrails in order and short-circuits on first block.
    This allows composing multiple safety checks into a single pipeline.

    Attributes:
        guardrails: List of guardrails in execution order
    """

    def __init__(
        self,
        guardrails: Optional[List[ActionGuardrail]] = None,
    ):
        """Initialize guardrail chain.

        Args:
            guardrails: Initial list of guardrails
        """
        self._guardrails: List[ActionGuardrail] = list(guardrails or [])

    @property
    def guardrails(self) -> List[ActionGuardrail]:
        """Get list of guardrails."""
        return self._guardrails.copy()

    def add_guardrail(self, guardrail: ActionGuardrail) -> None:
        """Add a guardrail to the end of the chain.

        Args:
            guardrail: Guardrail to add
        """
        self._guardrails.append(guardrail)

    def insert_guardrail(
        self,
        index: int,
        guardrail: ActionGuardrail
    ) -> None:
        """Insert a guardrail at a specific position.

        Args:
            index: Position to insert at
            guardrail: Guardrail to insert
        """
        self._guardrails.insert(index, guardrail)

    def remove_guardrail(self, name: str) -> bool:
        """Remove a guardrail by name.

        Args:
            name: Name of guardrail to remove

        Returns:
            True if guardrail was found and removed
        """
        for i, g in enumerate(self._guardrails):
            if g.name == name:
                self._guardrails.pop(i)
                return True
        return False

    def get_guardrail(self, name: str) -> Optional[ActionGuardrail]:
        """Get a guardrail by name.

        Args:
            name: Name of guardrail to find

        Returns:
            The guardrail if found, None otherwise
        """
        for g in self._guardrails:
            if g.name == name:
                return g
        return None

    def clear(self) -> None:
        """Remove all guardrails from the chain."""
        self._guardrails.clear()

    def __len__(self) -> int:
        """Get number of guardrails in chain."""
        return len(self._guardrails)

    def __iter__(self):
        """Iterate over guardrails."""
        return iter(self._guardrails)

    async def check(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> ActionGuardrailResult:
        """Check all guardrails in sequence.

        Short-circuits and returns immediately when a guardrail blocks.
        If all guardrails pass, returns an allow result.

        Args:
            state: Current agent state
            action: Proposed action

        Returns:
            ActionGuardrailResult from first blocking guardrail,
            or allow result if all pass
        """
        if not self._guardrails:
            return ActionGuardrailResult.allow()

        for guardrail in self._guardrails:
            try:
                result = await guardrail.check(state, action)

                if not result.allowed:
                    logger.info(
                        f"Action blocked by guardrail '{guardrail.name}': "
                        f"{result.message}"
                    )
                    return result

            except Exception as e:
                logger.error(
                    f"Error in guardrail '{guardrail.name}': {e}",
                    exc_info=True
                )
                # Fail closed - block on errors
                return ActionGuardrailResult.block(
                    message=f"Guardrail error: {e}",
                    guardrail_name=guardrail.name,
                    error=str(e)
                )

        return ActionGuardrailResult.allow()

    async def check_all(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> List[ActionGuardrailResult]:
        """Check all guardrails and return all results.

        Unlike check(), this does not short-circuit and runs
        all guardrails regardless of results.

        Args:
            state: Current agent state
            action: Proposed action

        Returns:
            List of results from all guardrails
        """
        results = []

        for guardrail in self._guardrails:
            try:
                result = await guardrail.check(state, action)
                results.append(result)
            except Exception as e:
                logger.error(
                    f"Error in guardrail '{guardrail.name}': {e}",
                    exc_info=True
                )
                results.append(ActionGuardrailResult.block(
                    message=f"Guardrail error: {e}",
                    guardrail_name=guardrail.name,
                    error=str(e)
                ))

        return results
