"""Factory functions for creating action guardrail chains."""

import logging
from typing import Any, Dict, List, Optional

from guardrails.action_base import ActionGuardrail
from guardrails.action_chain import ActionGuardrailChain
from guardrails.hint_policy import HintPolicyGuardrail
from guardrails.kb_search_limit import KBSearchLimitGuardrail
from guardrails.tool_whitelist import ToolWhitelistGuardrail

logger = logging.getLogger(__name__)


def create_action_guardrail_chain(
    config: Optional[Any] = None,
    enforce_hint_policy: bool = True,
    enforce_kb_search_limit: bool = True,
    enforce_tool_whitelist: bool = True,
    allowed_tools: Optional[List[str]] = None,
    max_hints_by_difficulty: Optional[Dict[str, int]] = None,
) -> ActionGuardrailChain:
    """Create an action guardrail chain from configuration.

    This factory function creates a properly configured chain of
    guardrails based on the provided settings.

    Args:
        config: AgentBehaviorConfig object (optional)
            If provided, settings are extracted from config.
            Individual parameters override config values.
        enforce_hint_policy: Whether to enforce hint limits
        enforce_kb_search_limit: Whether to limit KB searches
        enforce_tool_whitelist: Whether to restrict tools
        allowed_tools: List of allowed tool names
        max_hints_by_difficulty: Max hints per difficulty level

    Returns:
        Configured ActionGuardrailChain
    """
    guardrails: List[ActionGuardrail] = []

    # Extract settings from config if provided
    if config is not None:
        # Try to get attributes from config object
        enforce_hint_policy = getattr(
            config, "enforce_hint_policy", enforce_hint_policy
        )

        # KB search limit based on strategy
        kb_strategy = getattr(config, "kb_search_strategy", None)
        if kb_strategy is not None:
            # Only enforce limit for strategies that have limits
            kb_strategy_str = str(kb_strategy).lower()
            enforce_kb_search_limit = kb_strategy_str in [
                "prefetch_plus_llm",
                "llm_decides",
                "intent_based",
            ]

        # Tool whitelist based on tool selection mode
        tool_mode = getattr(config, "tool_selection_mode", None)
        if tool_mode is not None:
            tool_mode_str = str(tool_mode).lower()
            enforce_tool_whitelist = tool_mode_str in ["guided", "fixed"]

        # Get allowed tools from config
        if allowed_tools is None:
            allowed_tools = getattr(config, "allowed_tools", None)

    # Add hint policy guardrail
    if enforce_hint_policy:
        hint_guardrail = HintPolicyGuardrail(
            enabled=True,
            max_hints_by_difficulty=max_hints_by_difficulty,
        )
        guardrails.append(hint_guardrail)
        logger.debug("Added HintPolicyGuardrail to chain")

    # Add KB search limit guardrail
    if enforce_kb_search_limit:
        kb_guardrail = KBSearchLimitGuardrail(enabled=True)
        guardrails.append(kb_guardrail)
        logger.debug("Added KBSearchLimitGuardrail to chain")

    # Add tool whitelist guardrail
    if enforce_tool_whitelist:
        whitelist_guardrail = ToolWhitelistGuardrail(
            allowed_tools=allowed_tools,
            enabled=True,
        )
        guardrails.append(whitelist_guardrail)
        logger.debug("Added ToolWhitelistGuardrail to chain")

    chain = ActionGuardrailChain(guardrails=guardrails)
    logger.info(
        f"Created guardrail chain with {len(guardrails)} guardrails: "
        f"{[g.name for g in guardrails]}"
    )

    return chain


def create_minimal_chain() -> ActionGuardrailChain:
    """Create a minimal guardrail chain with only tool whitelist.

    Useful for testing or when minimal restrictions are needed.

    Returns:
        ActionGuardrailChain with only ToolWhitelistGuardrail
    """
    return ActionGuardrailChain(guardrails=[
        ToolWhitelistGuardrail(enabled=True)
    ])


def create_strict_chain(
    allowed_tools: Optional[List[str]] = None,
    max_hints: int = 2,
) -> ActionGuardrailChain:
    """Create a strict guardrail chain with all guardrails enabled.

    Useful for production or when maximum safety is required.

    Args:
        allowed_tools: List of allowed tools
        max_hints: Maximum hints for all difficulty levels

    Returns:
        ActionGuardrailChain with all guardrails
    """
    max_hints_by_difficulty = {
        "easy": max_hints,
        "medium": max_hints,
        "hard": max_hints,
    }

    return ActionGuardrailChain(guardrails=[
        HintPolicyGuardrail(
            enabled=True,
            max_hints_by_difficulty=max_hints_by_difficulty,
        ),
        KBSearchLimitGuardrail(enabled=True),
        ToolWhitelistGuardrail(
            allowed_tools=allowed_tools,
            enabled=True,
        ),
    ])


def create_empty_chain() -> ActionGuardrailChain:
    """Create an empty guardrail chain that allows everything.

    Useful for testing or when no restrictions are needed.

    Returns:
        Empty ActionGuardrailChain
    """
    return ActionGuardrailChain(guardrails=[])
