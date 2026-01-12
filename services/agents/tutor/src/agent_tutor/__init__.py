"""Agent Tutor - Specialized AI Tutor Agent."""

__version__ = "0.1.0"
__author__ = "AI Buddy Team"

from agent_tutor.tutor_agent import TutorAgent, TutorAgentConfig
from agent_tutor.normalization import NormalizationPipeline, NormalizationConfig
from agent_tutor.context import ContextManager, ContextConfig
from agent_tutor.retrieval import ToolSearch, RetrievalConfig

__all__ = [
    # Version
    "__version__",
    # Tutor Agent
    "TutorAgent",
    "TutorAgentConfig",
    # Normalization
    "NormalizationPipeline",
    "NormalizationConfig",
    # Context
    "ContextManager",
    "ContextConfig",
    # Retrieval
    "ToolSearch",
    "RetrievalConfig",
]
