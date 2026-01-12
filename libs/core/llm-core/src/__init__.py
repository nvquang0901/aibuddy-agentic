"""
LLM Core Package
Provides prompt library and related utilities for AI Buddy
"""
from .prompt_library import (
    PromptLibrary,
    PromptMetadata,
    get_prompt_library,
    load_prompt,
    render_prompt
)
from .prompt_reloader import (
    PromptReloader,
    start_hot_reload,
    stop_hot_reload,
    is_hot_reload_running
)
from .composed_prompt import (
    ComposedPrompt,
    PromptLayer,
    TokenBudget
)
from .token_manager import (
    TokenManager,
    get_token_manager,
    count_tokens
)
from .prompt_composer import (
    PromptComposer,
    ValidationError,
    get_prompt_composer,
    compose_prompt
)
from .config import (
    LLMCoreConfig,
    get_config
)

__all__ = [
    # Prompt Library
    "PromptLibrary",
    "PromptMetadata",
    "get_prompt_library",
    "load_prompt",
    "render_prompt",

    # Hot Reload
    "PromptReloader",
    "start_hot_reload",
    "stop_hot_reload",
    "is_hot_reload_running",

    # Composed Prompt
    "ComposedPrompt",
    "PromptLayer",
    "TokenBudget",

    # Token Manager
    "TokenManager",
    "get_token_manager",
    "count_tokens",

    # Prompt Composer
    "PromptComposer",
    "ValidationError",
    "get_prompt_composer",
    "compose_prompt",

    # Config
    "LLMCoreConfig",
    "get_config",
]

__version__ = "0.1.0"
