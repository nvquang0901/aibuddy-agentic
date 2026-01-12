"""Orchestrator - Multi-Agent Coordinator."""

__version__ = "0.1.0"

from orchestrator.coordinator import Orchestrator
from orchestrator.config import (
    OrchestratorConfig,
    AgentEndpoint,
    AgentEndpointsConfig,
    get_agent_endpoints,
    get_default_config,
)

# Export from new modules for convenience
from orchestrator.agents import AgentStatus, AgentManager, IAgentManager
from orchestrator.content import ContentHandler, IContentHandler
from orchestrator.qa_bank import QABankSearcher, IQABankSearcher
from orchestrator.routing import Router, IRouter

__all__ = [
    "__version__",
    # Main class
    "Orchestrator",
    # Config
    "OrchestratorConfig",
    "AgentEndpoint",
    "AgentEndpointsConfig",
    "get_agent_endpoints",
    "get_default_config",
    # Agents
    "AgentStatus",
    "AgentManager",
    "IAgentManager",
    # Content
    "ContentHandler",
    "IContentHandler",
    # QA Bank
    "QABankSearcher",
    "IQABankSearcher",
    # Routing
    "Router",
    "IRouter",
]
