"""
Endpoints Configuration
Settings for Orchestrator and Agent endpoint URLs
"""
from typing import Optional, Dict
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EndpointsConfig(BaseSettings):
    """
    Configuration for service endpoint URLs.

    Environment Variables:
        ORCHESTRATOR_URL: Orchestrator service URL
        AGENT_TTNT_URL: TTNT agent URL
        AGENT_VHNT_URL: VHNT agent URL
        AGENT_HTLT_URL: HTLT agent URL
        AGENT_SD_URL: SD agent URL
        AGENT_BLOCK_URL: Block agent URL
        AGENT_TUTOR_URL: Tutor agent URL
        AGENT_SUMMARY_URL: Summary agent URL
        AGENT_INTERACTIVE_LESSON_URL: Interactive Lesson agent URL
        MCP_SERVER_URL: MCP Server URL
    """

    # Orchestrator
    orchestrator_url: str = Field(
        default="http://ai-buddy-orchestrator:8000",
        validation_alias=AliasChoices("ORCHESTRATOR_URL", "orchestrator_url"),
        description="Orchestrator service URL"
    )

    # Subject-specific agents
    agent_ttnt_url: str = Field(
        default="http://ai-buddy-agent-ttnt:8001",
        validation_alias=AliasChoices("AGENT_TTNT_URL", "agent_ttnt_url"),
        description="TTNT agent URL"
    )
    agent_vhnt_url: str = Field(
        default="http://ai-buddy-agent-vhnt:8003",
        validation_alias=AliasChoices("AGENT_VHNT_URL", "agent_vhnt_url"),
        description="VHNT agent URL"
    )
    agent_htlt_url: str = Field(
        default="http://ai-buddy-agent-htlt:8002",
        validation_alias=AliasChoices("AGENT_HTLT_URL", "agent_htlt_url"),
        description="HTLT agent URL"
    )
    agent_sd_url: str = Field(
        default="http://ai-buddy-agent-sd:8004",
        validation_alias=AliasChoices("AGENT_SD_URL", "agent_sd_url"),
        description="SD agent URL"
    )
    agent_block_url: str = Field(
        default="http://ai-buddy-agent-block:8005",
        validation_alias=AliasChoices("AGENT_BLOCK_URL", "agent_block_url"),
        description="Block agent URL"
    )

    # Generic agents
    agent_tutor_url: str = Field(
        default="http://ai-buddy-agent-tutor:8010",
        validation_alias=AliasChoices("AGENT_TUTOR_URL", "agent_tutor_url"),
        description="Tutor agent URL"
    )
    agent_summary_url: str = Field(
        default="http://ai-buddy-agent-summary:8012",
        validation_alias=AliasChoices("AGENT_SUMMARY_URL", "agent_summary_url"),
        description="Summary agent URL"
    )
    agent_interactive_lesson_url: str = Field(
        default="http://ai-buddy-agent-interactive-lesson:8013",
        validation_alias=AliasChoices("AGENT_INTERACTIVE_LESSON_URL", "agent_interactive_lesson_url"),
        description="Interactive Lesson agent URL"
    )

    # MCP Server
    mcp_server_url: str = Field(
        default="http://ai-buddy-mcp-gateway:8001",
        validation_alias=AliasChoices("MCP_SERVER_URL", "mcp_server_url"),
        description="MCP Server URL"
    )

    # MCP Tools Learning (for content tools: fetch_book_pdf, fetch_practice_data, fetch_scorm_data)
    mcp_tools_learning_url: str = Field(
        default="http://ai-buddy-mcp-tools-learning:8004",
        validation_alias=AliasChoices("MCP_TOOLS_LEARNING_URL", "mcp_tools_learning_url"),
        description="MCP Tools Learning service URL"
    )

    # MCP Tools External (for TTS/STT services)
    mcp_tools_external_url: str = Field(
        default="http://mcp-tools-external:8003",
        validation_alias=AliasChoices("MCP_TOOLS_EXTERNAL_URL", "mcp_tools_external_url"),
        description="MCP Tools External service URL (TTS/STT)"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_agent_url(self, agent_name: str) -> Optional[str]:
        """
        Get URL for an agent by name.

        Args:
            agent_name: Agent name (ttnt, vhnt, htlt, sd, block, tutor, summary, interactive_lesson)

        Returns:
            Agent URL or None if not found
        """
        url_map = {
            "ttnt": self.agent_ttnt_url,
            "vhnt": self.agent_vhnt_url,
            "htlt": self.agent_htlt_url,
            "sd": self.agent_sd_url,
            "block": self.agent_block_url,
            "tutor": self.agent_tutor_url,
            "summary": self.agent_summary_url,
            "interactive_lesson": self.agent_interactive_lesson_url,
        }
        return url_map.get(agent_name.lower())

    def get_all_agent_urls(self) -> Dict[str, str]:
        """
        Get all agent URLs as a dictionary.

        Returns:
            Dictionary mapping agent names to URLs
        """
        return {
            "ttnt": self.agent_ttnt_url,
            "vhnt": self.agent_vhnt_url,
            "htlt": self.agent_htlt_url,
            "sd": self.agent_sd_url,
            "block": self.agent_block_url,
            "tutor": self.agent_tutor_url,
            "summary": self.agent_summary_url,
            "interactive_lesson": self.agent_interactive_lesson_url,
        }

    def get_subject_agent_urls(self) -> Dict[str, str]:
        """
        Get only subject-specific agent URLs.

        Returns:
            Dictionary mapping subject codes to URLs
        """
        return {
            "ttnt": self.agent_ttnt_url,
            "vhnt": self.agent_vhnt_url,
            "htlt": self.agent_htlt_url,
            "sd": self.agent_sd_url,
            "block": self.agent_block_url,
        }


# Global config instance
_endpoints_config: Optional[EndpointsConfig] = None


def get_endpoints_config() -> EndpointsConfig:
    """Get or create global endpoints config instance."""
    global _endpoints_config
    if _endpoints_config is None:
        _endpoints_config = EndpointsConfig()
    return _endpoints_config


def reset_endpoints_config() -> None:
    """
    Reset the endpoints config for test isolation.

    This allows a fresh config to be created on next access.
    """
    global _endpoints_config
    _endpoints_config = None
