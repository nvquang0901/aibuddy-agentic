"""
Agent Behavior Config
Configurable behavior system for AI Buddy agents
"""

from agent_behavior_config.enums import (
    IntentDetectionMode,
    KBSearchStrategy,
    ToolSelectionMode,
    DifficultyLevel,
    HINT_LIMITS,
)

from agent_behavior_config.config import (
    AgentBehaviorConfig,
    get_config,
    reset_config,
)

from agent_behavior_config.profiles import (
    ProfileLoader,
    ProfileNotFoundError,
    load_profile,
    create_config_from_profile,
    BUILTIN_PROFILES,
)

from agent_behavior_config.validation import (
    ConfigurationError,
    ValidationResult,
    validate_config,
    validate_or_raise,
    log_active_config,
    get_config_summary,
)

__all__ = [
    # Enums
    "IntentDetectionMode",
    "KBSearchStrategy",
    "ToolSelectionMode",
    "DifficultyLevel",
    "HINT_LIMITS",
    # Config
    "AgentBehaviorConfig",
    "get_config",
    "reset_config",
    # Profiles
    "ProfileLoader",
    "ProfileNotFoundError",
    "load_profile",
    "create_config_from_profile",
    "BUILTIN_PROFILES",
    # Validation
    "ConfigurationError",
    "ValidationResult",
    "validate_config",
    "validate_or_raise",
    "log_active_config",
    "get_config_summary",
]

__version__ = "0.1.0"
