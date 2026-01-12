"""Common Utilities.

Provides shared utilities:
- Config: BaseAgentConfig, get_base_config
- Logging: configure_logging, get_logger
- Text: normalize_text, clean_response, truncate_text
"""

from agent_commons.utils.config import (
    BaseAgentConfig,
    get_base_config,
    set_base_config,
    reset_config,
    ThreadSafeConfigHolder,
)
from agent_commons.utils.logging import (
    configure_logging,
    get_logger,
    bind_context,
    clear_context,
    LogContext,
    log_request,
    log_response,
    log_error,
    log_tool_call,
    log_llm_call,
)
from agent_commons.utils.text import (
    normalize_text,
    normalize_query,
    remove_special_chars,
    clean_response,
    format_code_blocks,
    truncate_text,
    post_process_response,
    strip_markdown,
    extract_code_blocks,
    count_words,
    estimate_tokens,
    truncate_to_word_limit,
)
from agent_commons.utils.metadata import (
    safe_get,
    safe_get_int,
    safe_get_str,
    safe_get_bool,
    safe_get_list,
    safe_get_dict,
    extract_grade,
    merge_metadata,
)

__all__ = [
    # Config
    "BaseAgentConfig",
    "get_base_config",
    "set_base_config",
    "reset_config",
    "ThreadSafeConfigHolder",
    # Logging
    "configure_logging",
    "get_logger",
    "bind_context",
    "clear_context",
    "LogContext",
    "log_request",
    "log_response",
    "log_error",
    "log_tool_call",
    "log_llm_call",
    # Text
    "normalize_text",
    "normalize_query",
    "remove_special_chars",
    "clean_response",
    "format_code_blocks",
    "truncate_text",
    "post_process_response",
    "strip_markdown",
    "extract_code_blocks",
    "count_words",
    "estimate_tokens",
    "truncate_to_word_limit",
    # Metadata
    "safe_get",
    "safe_get_int",
    "safe_get_str",
    "safe_get_bool",
    "safe_get_list",
    "safe_get_dict",
    "extract_grade",
    "merge_metadata",
]
