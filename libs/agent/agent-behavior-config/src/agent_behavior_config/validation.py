"""
Configuration Validation
Validates configuration values and logs active config
"""
import structlog
from typing import List, Optional

from .config import AgentBehaviorConfig
from .enums import IntentDetectionMode, KBSearchStrategy, ToolSelectionMode

logger = structlog.get_logger(__name__)


class ConfigurationError(Exception):
    """Raised when configuration is invalid."""
    pass


class ValidationResult:
    """Result of configuration validation."""

    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


def validate_config(config: AgentBehaviorConfig) -> ValidationResult:
    """
    Validate configuration values.

    Args:
        config: Configuration to validate

    Returns:
        ValidationResult with any errors/warnings
    """
    result = ValidationResult()

    # Validate confidence threshold
    if not 0.0 <= config.intent_confidence_threshold <= 1.0:
        result.add_error(
            f"intent_confidence_threshold must be between 0.0 and 1.0, "
            f"got {config.intent_confidence_threshold}"
        )

    # Validate max iterations
    if config.max_iterations < 1:
        result.add_error(f"max_iterations must be at least 1, got {config.max_iterations}")
    elif config.max_iterations > 20:
        result.add_warning(
            f"max_iterations={config.max_iterations} is very high, "
            "may cause excessive token usage"
        )

    # Validate KB search settings
    if config.kb_max_additional_searches < 0:
        result.add_error(
            f"kb_max_additional_searches must be non-negative, "
            f"got {config.kb_max_additional_searches}"
        )

    # Validate hint limits
    for level, attr in [("easy", "max_hints_easy"),
                        ("medium", "max_hints_medium"),
                        ("hard", "max_hints_hard")]:
        value = getattr(config, attr)
        if value < 0:
            result.add_error(f"{attr} must be non-negative, got {value}")

    # Warn about risky configurations
    if config.intent_detection_mode == IntentDetectionMode.LLM:
        result.add_warning(
            "intent_detection_mode=LLM is non-deterministic and costly, "
            "consider using HYBRID for production"
        )

    if config.kb_search_strategy == KBSearchStrategy.LLM_DECIDES:
        result.add_warning(
            "kb_search_strategy=LLM_DECIDES may skip important KB context, "
            "consider using PREFETCH_PLUS_LLM for reliability"
        )

    if config.tool_selection_mode == ToolSelectionMode.LLM_DRIVEN:
        result.add_warning(
            "tool_selection_mode=LLM_DRIVEN gives full control to LLM, "
            "consider using GUIDED for safety"
        )

    if not config.enforce_hint_policy:
        result.add_warning(
            "enforce_hint_policy=False may allow unlimited hints, "
            "enable for educational best practices"
        )

    # Validate allowed_tools
    if not config.allowed_tools:
        result.add_warning("allowed_tools is empty, agent may not function properly")

    return result


def validate_or_raise(config: AgentBehaviorConfig) -> None:
    """
    Validate configuration and raise if invalid.

    Args:
        config: Configuration to validate

    Raises:
        ConfigurationError: If configuration is invalid
    """
    result = validate_config(config)

    if not result.is_valid:
        raise ConfigurationError(
            f"Invalid configuration: {'; '.join(result.errors)}"
        )

    # Log warnings
    for warning in result.warnings:
        logger.warning("config_warning", message=warning)


def log_active_config(config: AgentBehaviorConfig) -> None:
    """
    Log active configuration on startup.

    Args:
        config: Active configuration
    """
    logger.info(
        "agent_config_loaded",
        profile=config.profile,
        intent_detection_mode=config.intent_detection_mode,
        kb_search_strategy=config.kb_search_strategy,
        tool_selection_mode=config.tool_selection_mode,
        enable_react_loop=config.enable_react_loop,
        max_iterations=config.max_iterations,
        enforce_hint_policy=config.enforce_hint_policy,
        enforce_kb_search_for_learning=config.enforce_kb_search_for_learning,
        is_deterministic=config.is_deterministic_mode(),
    )


def get_config_summary(config: AgentBehaviorConfig) -> str:
    """
    Get human-readable config summary.

    Args:
        config: Configuration to summarize

    Returns:
        Multi-line summary string
    """
    lines = [
        "Agent Behavior Configuration:",
        f"  Profile: {config.profile or 'default'}",
        f"  Intent Detection: {config.intent_detection_mode}",
        f"    - Confidence Threshold: {config.intent_confidence_threshold}",
        f"  KB Search Strategy: {config.kb_search_strategy}",
        f"    - Prefetch Enabled: {config.kb_prefetch_enabled}",
        f"    - Max Additional Searches: {config.kb_max_additional_searches}",
        f"  Tool Selection: {config.tool_selection_mode}",
        f"    - Allowed Tools: {', '.join(config.allowed_tools)}",
        f"  ReAct Loop: {'enabled' if config.enable_react_loop else 'disabled'}",
        f"    - Max Iterations: {config.max_iterations}",
        f"  Guardrails:",
        f"    - Enforce KB Search: {config.enforce_kb_search_for_learning}",
        f"    - Enforce Hint Policy: {config.enforce_hint_policy}",
        f"  Hint Limits: easy={config.max_hints_easy}, medium={config.max_hints_medium}, hard={config.max_hints_hard}",
        f"  Deterministic Mode: {config.is_deterministic_mode()}",
    ]
    return "\n".join(lines)
