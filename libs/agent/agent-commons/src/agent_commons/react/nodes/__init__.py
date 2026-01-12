"""Shared ReAct node implementations.

Provides reusable node functions for ReAct agent loops.
"""

from agent_commons.react.nodes.execute import base_execute_node
from agent_commons.react.nodes.observe import base_observe_node
from agent_commons.react.nodes.respond import base_respond_node
from agent_commons.react.nodes.reason_helpers import (
    should_use_direct_answer,
    detect_politics_topic,
    build_conversation_context,
    extract_kb_context,
)

__all__ = [
    # Nodes
    "base_execute_node",
    "base_observe_node",
    "base_respond_node",
    # Helpers
    "should_use_direct_answer",
    "detect_politics_topic",
    "build_conversation_context",
    "extract_kb_context",
]
