"""Global application configuration."""

from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    # Application
    app_name: str = Field(default="AI Buddy Agentic")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    # Server
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    cors_origins: str = Field(default="*")

    # LLM - OpenAI
    openai_api_key: Optional[str] = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")
    openai_base_url: Optional[str] = Field(default=None)

    # LLM - Anthropic
    anthropic_api_key: Optional[str] = Field(default=None)
    anthropic_model: str = Field(default="claude-3-opus-20240229")

    # LLM - Ollama
    ollama_host: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama2")

    # LLM Provider
    llm_provider: str = Field(default="openai")

    # Database - MongoDB (delegated to centralized DatabaseConfig)
    session_ttl_hours: int = Field(default=24)

    @property
    def mongodb_uri(self) -> str:
        """Get MongoDB connection URI from centralized DatabaseConfig."""
        from database import get_db_config
        return get_db_config().mongodb_uri

    @property
    def mongodb_database(self) -> str:
        """Get MongoDB database name from centralized DatabaseConfig."""
        from database import get_db_config
        return get_db_config().database_name

    # Qdrant
    qdrant_host: str = Field(
        default="http://localhost",
        validation_alias=AliasChoices("QDRANT_HOST", "qdrant_host")
    )
    qdrant_port: int = Field(
        default=6333,
        validation_alias=AliasChoices("QDRANT_PORT", "qdrant_port")
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QDRANT_API_KEY", "qdrant_api_key")
    )
    qdrant_collection: str = Field(default="tool_documents")
    qdrant_prefer_grpc: bool = Field(
        default=True,
        validation_alias=AliasChoices("QDRANT_PREFER_GRPC", "qdrant_prefer_grpc")
    )

    @property
    def qdrant_url(self) -> str:
        """Build Qdrant URL from host and port."""
        host = self.qdrant_host.rstrip('/')
        if not host.startswith('http'):
            host = f"http://{host}"
        return f"{host}:{self.qdrant_port}"

    # Tools
    weather_api_key: Optional[str] = Field(default=None)
    scorm_api_url: Optional[str] = Field(default=None)
    scorm_api_key: Optional[str] = Field(default=None)

    # Agent
    max_iterations: int = Field(default=10)
    iteration_timeout: int = Field(default=30)

    # MCP Server
    mcp_server_url: str = Field(
        default="http://mcp-gateway:8001",
        validation_alias=AliasChoices("MCP_SERVER_URL", "mcp_server_url")
    )

    # Context
    max_context_tokens: int = Field(default=20000)
    summarization_threshold: float = Field(default=0.8)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# Global settings instance
settings = Settings()


def get_llm_config():
    """Get LLM configuration from settings."""
    from src.llm import LLMConfig, OpenAIConfig, AnthropicConfig, OllamaConfig

    return LLMConfig(
        openai=OpenAIConfig(
            api_key=settings.openai_api_key or "",
            model=settings.openai_model,
            base_url=settings.openai_base_url,
        ),
        anthropic=AnthropicConfig(
            api_key=settings.anthropic_api_key or "",
            model=settings.anthropic_model,
        ),
        ollama=OllamaConfig(
            host=settings.ollama_host,
            model=settings.ollama_model,
        ),
        default_provider=settings.llm_provider,
    )


def get_db_config():
    """Get database configuration from settings."""
    from src.database import DatabaseConfig

    return DatabaseConfig(
        uri=settings.mongodb_uri,
        database=settings.mongodb_database,
        session_ttl_hours=settings.session_ttl_hours,
    )


def get_retrieval_config():
    """Get retrieval configuration from settings."""
    from src.retrieval import RetrievalConfig, QdrantConfig

    return RetrievalConfig(
        qdrant=QdrantConfig(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection,
        ),
    )


def get_tools_config():
    """Get tools configuration from settings."""
    from src.tools import ToolsConfig

    return ToolsConfig(
        weather_api_key=settings.weather_api_key,
        scorm_api_url=settings.scorm_api_url,
        scorm_api_key=settings.scorm_api_key,
    )


def get_agent_config():
    """Get agent configuration from settings."""
    from src.agent import AgentLoopConfig

    return AgentLoopConfig(
        max_iterations=settings.max_iterations,
        iteration_timeout=settings.iteration_timeout,
    )


def get_context_config():
    """Get context configuration from settings."""
    from src.context import ContextConfig

    return ContextConfig(
        max_tokens=settings.max_context_tokens,
        summarization_threshold=settings.summarization_threshold,
    )


def reset_settings() -> None:
    """Reset global settings for test isolation."""
    global settings
    settings = Settings()
