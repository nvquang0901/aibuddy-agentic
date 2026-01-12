"""Agent module with ReAct pattern implementation."""

from agent_tutor.agent.config import AgentLoopConfig
from agent_tutor.agent.context import AgentContext
from agent_tutor.agent.state import AgentLoopState, AgentAction, AgentObservation, create_initial_state
from agent_tutor.agent.parser import ReActOutputParser, ParseResult
from agent_tutor.agent.fallback import FallbackHandler
from agent_tutor.agent.graph import create_agent_graph, compile_agent_graph, get_agent_graph
from agent_tutor.agent.loop import AgentLoop, AgentLoopResult

__all__ = [
    # Config
    "AgentLoopConfig",
    # Context (dependency injection)
    "AgentContext",
    # State
    "AgentLoopState",
    "AgentAction",
    "AgentObservation",
    "create_initial_state",
    # Parser
    "ReActOutputParser",
    "ParseResult",
    # Fallback
    "FallbackHandler",
    # Graph
    "create_agent_graph",
    "compile_agent_graph",
    "get_agent_graph",
    # Loop
    "AgentLoop",
    "AgentLoopResult",
]
