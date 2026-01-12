"""Orchestrator configuration."""

from typing import List, Optional
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentEndpoint(BaseModel):
    """Configuration for an agent endpoint."""

    name: str
    url: str
    description: str = ""
    capabilities: List[str] = Field(default_factory=list)
    enabled: bool = True
    priority: int = 0  # Higher = preferred


class AgentEndpointsConfig(BaseSettings):
    """Centralized agent endpoint URLs.

    Environment Variables:
        AGENT_TTNT_URL: URL for TTNT agent
        AGENT_VHNT_URL: URL for VHNT agent
        AGENT_HTLT_URL: URL for HTLT agent
        AGENT_SD_URL: URL for SD agent
        AGENT_BLOCK_URL: URL for Block agent
        AGENT_TUTOR_URL: URL for Tutor agent
        AGENT_SUMMARY_URL: URL for Summary agent
        AGENT_INTERACTIVE_LESSON_URL: URL for Interactive Lesson agent
    """

    ttnt_url: str = Field(
        default="http://ai-buddy-agent-ttnt:8001",
        validation_alias=AliasChoices("AGENT_TTNT_URL", "agent_ttnt_url"),
    )
    vhnt_url: str = Field(
        default="http://ai-buddy-agent-vhnt:8003",
        validation_alias=AliasChoices("AGENT_VHNT_URL", "agent_vhnt_url"),
    )
    htlt_url: str = Field(
        default="http://ai-buddy-agent-htlt:8002",
        validation_alias=AliasChoices("AGENT_HTLT_URL", "agent_htlt_url"),
    )
    sd_url: str = Field(
        default="http://ai-buddy-agent-sd:8004",
        validation_alias=AliasChoices("AGENT_SD_URL", "agent_sd_url"),
    )
    block_url: str = Field(
        default="http://ai-buddy-agent-block:8005",
        validation_alias=AliasChoices("AGENT_BLOCK_URL", "agent_block_url"),
    )
    tutor_url: str = Field(
        default="http://ai-buddy-agent-tutor:8010",
        validation_alias=AliasChoices("AGENT_TUTOR_URL", "agent_tutor_url"),
    )
    summary_url: str = Field(
        default="http://ai-buddy-agent-summary:8012",
        validation_alias=AliasChoices("AGENT_SUMMARY_URL", "agent_summary_url"),
    )
    interactive_lesson_url: str = Field(
        default="http://ai-buddy-agent-interactive-lesson:8013",
        validation_alias=AliasChoices("AGENT_INTERACTIVE_LESSON_URL", "agent_interactive_lesson_url"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_url(self, agent_name: str) -> Optional[str]:
        """Get URL for an agent by name."""
        url_map = {
            "ttnt": self.ttnt_url,
            "vhnt": self.vhnt_url,
            "htlt": self.htlt_url,
            "sd": self.sd_url,
            "block": self.block_url,
            "tutor": self.tutor_url,
            "summary": self.summary_url,
            "interactive_lesson": self.interactive_lesson_url,
        }
        return url_map.get(agent_name)

    def as_dict(self) -> dict[str, str]:
        """Get all agent URLs as a dictionary."""
        return {
            "ttnt": self.ttnt_url,
            "vhnt": self.vhnt_url,
            "htlt": self.htlt_url,
            "sd": self.sd_url,
            "block": self.block_url,
            "tutor": self.tutor_url,
            "summary": self.summary_url,
            "interactive_lesson": self.interactive_lesson_url,
        }


# Singleton for AgentEndpointsConfig
_endpoints_config: Optional[AgentEndpointsConfig] = None


def get_agent_endpoints() -> AgentEndpointsConfig:
    """Get agent endpoints config singleton."""
    global _endpoints_config
    if _endpoints_config is None:
        _endpoints_config = AgentEndpointsConfig()
    return _endpoints_config


def reset_agent_endpoints() -> None:
    """Reset agent endpoints config for test isolation."""
    global _endpoints_config
    _endpoints_config = None


class OrchestratorConfig(BaseSettings):
    """Orchestrator configuration."""

    name: str = Field(
        default="orchestrator",
        validation_alias=AliasChoices("ORCHESTRATOR_NAME", "orchestrator_name"),
    )
    version: str = Field(
        default="0.1.0",
        validation_alias=AliasChoices("ORCHESTRATOR_VERSION", "orchestrator_version"),
    )
    host: str = Field(
        default="0.0.0.0",
        validation_alias=AliasChoices("ORCHESTRATOR_HOST", "orchestrator_host"),
    )
    port: int = Field(
        default=8000,
        validation_alias=AliasChoices("ORCHESTRATOR_PORT", "orchestrator_port"),
    )
    cors_allowed_origins: str = Field(
        default="http://localhost:3000,http://localhost:8080",
        validation_alias=AliasChoices("CORS_ALLOWED_ORIGINS", "cors_allowed_origins"),
    )

    def get_cors_origins(self) -> List[str]:
        """Parse CORS origins from comma-separated string."""
        origins = [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]
        return origins if origins else ["*"]

    # Agent endpoints
    agents: List[AgentEndpoint] = Field(default_factory=list)

    # Routing settings
    use_llm_routing: bool = Field(
        default=True,
        validation_alias=AliasChoices("ORCHESTRATOR_USE_LLM_ROUTING", "orchestrator_use_llm_routing"),
    )
    default_agent: str = Field(
        default="tutor",
        validation_alias=AliasChoices("ORCHESTRATOR_DEFAULT_AGENT", "orchestrator_default_agent"),
    )

    # Health check
    health_check_interval: float = Field(
        default=30.0,
        validation_alias=AliasChoices("ORCHESTRATOR_HEALTH_CHECK_INTERVAL", "orchestrator_health_check_interval"),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_default_config() -> OrchestratorConfig:
    """Get default configuration using env-based agent endpoints."""
    endpoints = get_agent_endpoints()

    return OrchestratorConfig(
        agents=[
            # Subject-specific agents
            AgentEndpoint(
                name="ttnt",
                url=endpoints.ttnt_url,
                description="AI Tutor cho môn Trí tuệ nhân tạo",
                capabilities=["teaching", "chat", "tool_use", "rag"],
                priority=10,
            ),
            AgentEndpoint(
                name="vhnt",
                url=endpoints.vhnt_url,
                description="AI Tutor cho môn Giáo dục văn hóa - nghệ thuật",
                capabilities=["teaching", "chat", "tool_use", "rag"],
                priority=10,
            ),
            AgentEndpoint(
                name="htlt",
                url=endpoints.htlt_url,
                description="AI Tutor cho môn Hành trình lí tưởng - Tuổi trẻ Việt Nam",
                capabilities=["teaching", "chat", "tool_use", "rag"],
                priority=10,
            ),
            AgentEndpoint(
                name="sd",
                url=endpoints.sd_url,
                description="AI Tutor cho môn Sống đẹp theo gương Bác Hồ",
                capabilities=["teaching", "chat", "tool_use", "rag"],
                priority=10,
            ),
            AgentEndpoint(
                name="block",
                url=endpoints.block_url,
                description="AI Tutor cho môn Lập trình trực quan",
                capabilities=["teaching", "chat", "tool_use", "rag"],
                priority=10,
            ),
            # Generic tutor (independent agent)
            AgentEndpoint(
                name="tutor",
                url=endpoints.tutor_url,
                description="AI Tutor tổng hợp",
                capabilities=["teaching", "chat", "tool_use", "rag"],
                priority=5,
            ),
            # Summary agent
            AgentEndpoint(
                name="summary",
                url=endpoints.summary_url,
                description="Agent tóm tắt bài học",
                capabilities=["summary", "chat"],
                priority=8,
            ),
            # Interactive Lesson agent
            AgentEndpoint(
                name="interactive_lesson",
                url=endpoints.interactive_lesson_url,
                description="Agent thực hành bài học tương tác",
                capabilities=["practice", "interactive", "chat"],
                priority=8,
            ),
        ]
    )
