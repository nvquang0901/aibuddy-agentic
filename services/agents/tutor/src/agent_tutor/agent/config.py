"""Agent configuration."""

from typing import Optional
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentLoopConfig(BaseSettings):
    """Configuration for agent loop."""

    # Iteration limits
    max_iterations: int = Field(
        default=10,
        validation_alias=AliasChoices("AGENT_MAX_ITERATIONS", "agent_max_iterations"),
    )
    min_iterations: int = Field(
        default=1,
        validation_alias=AliasChoices("AGENT_MIN_ITERATIONS", "agent_min_iterations"),
    )

    # Timeouts
    llm_timeout: float = Field(
        default=60.0,
        validation_alias=AliasChoices("AGENT_LLM_TIMEOUT", "agent_llm_timeout"),
    )
    tool_timeout: float = Field(
        default=30.0,
        validation_alias=AliasChoices("AGENT_TOOL_TIMEOUT", "agent_tool_timeout"),
    )
    total_timeout: float = Field(
        default=300.0,
        validation_alias=AliasChoices("AGENT_TOTAL_TIMEOUT", "agent_total_timeout"),
    )

    # Fallback
    enable_fallback: bool = Field(
        default=True,
        validation_alias=AliasChoices("AGENT_ENABLE_FALLBACK", "agent_enable_fallback"),
    )
    fallback_template: str = Field(
        default=(
            "I apologize, but I wasn't able to complete your request. "
            "Please try rephrasing your question or breaking it into smaller parts."
        ),
        validation_alias=AliasChoices("AGENT_FALLBACK_TEMPLATE", "agent_fallback_template"),
    )
    fallback_template_vi: str = Field(
        default=(
            "Xin lỗi, tôi không thể hoàn thành yêu cầu của bạn. "
            "Vui lòng thử diễn đạt lại câu hỏi hoặc chia nhỏ thành các phần."
        ),
        validation_alias=AliasChoices("AGENT_FALLBACK_TEMPLATE_VI", "agent_fallback_template_vi"),
    )

    # Logging
    enable_logging: bool = Field(
        default=True,
        validation_alias=AliasChoices("AGENT_ENABLE_LOGGING", "agent_enable_logging"),
    )
    log_thoughts: bool = Field(
        default=True,
        validation_alias=AliasChoices("AGENT_LOG_THOUGHTS", "agent_log_thoughts"),
    )
    log_actions: bool = Field(
        default=True,
        validation_alias=AliasChoices("AGENT_LOG_ACTIONS", "agent_log_actions"),
    )

    # Token limits
    max_prompt_tokens: int = Field(
        default=4096,
        validation_alias=AliasChoices("AGENT_MAX_PROMPT_TOKENS", "agent_max_prompt_tokens"),
    )
    max_response_tokens: int = Field(
        default=2048,
        validation_alias=AliasChoices("AGENT_MAX_RESPONSE_TOKENS", "agent_max_response_tokens"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
