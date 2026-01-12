"""
Profile Loader
Load configuration profiles from YAML files
"""
import os
from pathlib import Path
from typing import Dict, Any, Optional
import yaml

from .config import AgentBehaviorConfig
from .enums import IntentDetectionMode, KBSearchStrategy, ToolSelectionMode


# Default profiles directory
PROFILES_DIR = Path(__file__).parent.parent.parent / "profiles"


# Built-in profile definitions (fallback if YAML not found)
BUILTIN_PROFILES: Dict[str, Dict[str, Any]] = {
    "production": {
        "profile": "production",
        "intent_detection_mode": IntentDetectionMode.KEYWORD,
        "kb_search_strategy": KBSearchStrategy.ALWAYS,
        "tool_selection_mode": ToolSelectionMode.FIXED_PIPELINE,
        "enable_react_loop": False,
        "enforce_kb_search_for_learning": True,
        "enforce_hint_policy": True,
    },
    "balanced": {
        "profile": "balanced",
        "intent_detection_mode": IntentDetectionMode.HYBRID,
        "intent_confidence_threshold": 0.8,
        "kb_search_strategy": KBSearchStrategy.PREFETCH_PLUS_LLM,
        "kb_max_additional_searches": 2,
        "tool_selection_mode": ToolSelectionMode.GUIDED,
        "enable_react_loop": True,
        "max_iterations": 5,
        "enforce_kb_search_for_learning": True,
        "enforce_hint_policy": True,
    },
    "experimental": {
        "profile": "experimental",
        "intent_detection_mode": IntentDetectionMode.LLM,
        "kb_search_strategy": KBSearchStrategy.LLM_DECIDES,
        "tool_selection_mode": ToolSelectionMode.LLM_DRIVEN,
        "enable_react_loop": True,
        "max_iterations": 10,
        "enforce_kb_search_for_learning": False,
        "enforce_hint_policy": False,
    },
}


class ProfileNotFoundError(Exception):
    """Raised when a profile cannot be found."""
    pass


class ProfileLoader:
    """Load and merge configuration profiles."""

    def __init__(self, profiles_dir: Optional[Path] = None):
        """
        Initialize profile loader.

        Args:
            profiles_dir: Directory containing profile YAML files
        """
        self.profiles_dir = profiles_dir or PROFILES_DIR

    def load_profile(self, profile_name: str) -> Dict[str, Any]:
        """
        Load a profile by name.

        Args:
            profile_name: Name of the profile (production, balanced, experimental)

        Returns:
            Profile configuration dict

        Raises:
            ProfileNotFoundError: If profile cannot be found
        """
        # Try to load from YAML file first
        yaml_path = self.profiles_dir / f"{profile_name}.yaml"
        if yaml_path.exists():
            with open(yaml_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)

        # Fall back to built-in profiles
        if profile_name in BUILTIN_PROFILES:
            return BUILTIN_PROFILES[profile_name].copy()

        raise ProfileNotFoundError(f"Profile '{profile_name}' not found")

    def create_config(
        self,
        profile_name: Optional[str] = None,
        **overrides: Any
    ) -> AgentBehaviorConfig:
        """
        Create config from profile with optional overrides.

        Args:
            profile_name: Name of base profile (optional)
            **overrides: Key-value overrides for config

        Returns:
            Configured AgentBehaviorConfig instance
        """
        config_dict = {}

        # Load profile if specified
        if profile_name:
            config_dict = self.load_profile(profile_name)

        # Apply overrides
        config_dict.update(overrides)

        # Create config (env vars will also be applied by pydantic-settings)
        return AgentBehaviorConfig(**config_dict)

    def list_profiles(self) -> list[str]:
        """List available profile names."""
        profiles = list(BUILTIN_PROFILES.keys())

        # Add any additional YAML profiles
        if self.profiles_dir.exists():
            for yaml_file in self.profiles_dir.glob("*.yaml"):
                name = yaml_file.stem
                if name not in profiles:
                    profiles.append(name)

        return sorted(profiles)


# Convenience functions
def load_profile(profile_name: str) -> Dict[str, Any]:
    """Load a profile by name."""
    return ProfileLoader().load_profile(profile_name)


def create_config_from_profile(
    profile_name: Optional[str] = None,
    **overrides: Any
) -> AgentBehaviorConfig:
    """Create config from profile with optional overrides."""
    return ProfileLoader().create_config(profile_name, **overrides)
