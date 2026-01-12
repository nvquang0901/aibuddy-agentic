"""Tests for ReAct models (AgentAction, AgentObservation)."""

import pytest
from agent_commons.react import AgentAction, AgentObservation


class TestAgentAction:
    """Tests for AgentAction model."""

    def test_minimal_action(self):
        """Test creating action with only required field."""
        action = AgentAction(tool_name="kb_search")
        assert action.tool_name == "kb_search"
        assert action.tool_input == {}
        assert action.raw_output == ""

    def test_action_with_input(self):
        """Test creating action with tool input."""
        action = AgentAction(
            tool_name="kb_search",
            tool_input={"query": "test query", "top_k": 5},
        )
        assert action.tool_name == "kb_search"
        assert action.tool_input["query"] == "test query"
        assert action.tool_input["top_k"] == 5

    def test_action_with_raw_output(self):
        """Test creating action with raw LLM output."""
        raw = "Thought: I need to search.\nAction: kb_search\nAction Input: {}"
        action = AgentAction(
            tool_name="kb_search",
            tool_input={},
            raw_output=raw,
        )
        assert action.raw_output == raw

    def test_action_serialization(self):
        """Test action can be serialized to dict."""
        action = AgentAction(
            tool_name="respond",
            tool_input={"message": "Hello"},
        )
        data = action.model_dump()
        assert data["tool_name"] == "respond"
        assert data["tool_input"]["message"] == "Hello"

    def test_action_from_dict(self):
        """Test action can be created from dict."""
        data = {
            "tool_name": "kb_search",
            "tool_input": {"query": "test"},
            "raw_output": "test output",
        }
        action = AgentAction(**data)
        assert action.tool_name == "kb_search"
        assert action.tool_input["query"] == "test"


class TestAgentObservation:
    """Tests for AgentObservation model."""

    def test_successful_observation(self):
        """Test creating successful observation."""
        obs = AgentObservation(
            tool_name="kb_search",
            result={"content": "Some knowledge base content"},
            execution_time_ms=150.5,
        )
        assert obs.tool_name == "kb_search"
        assert obs.result["content"] == "Some knowledge base content"
        assert obs.error is None
        assert obs.blocked_by is None
        assert obs.execution_time_ms == 150.5
        assert obs.is_success is True
        assert obs.is_blocked is False

    def test_error_observation(self):
        """Test creating observation with error."""
        obs = AgentObservation(
            tool_name="kb_search",
            error="Connection timeout",
            execution_time_ms=5000.0,
        )
        assert obs.tool_name == "kb_search"
        assert obs.result is None
        assert obs.error == "Connection timeout"
        assert obs.is_success is False
        assert obs.is_blocked is False

    def test_blocked_observation(self):
        """Test creating observation blocked by guardrails."""
        obs = AgentObservation(
            tool_name="respond",
            blocked_by="content_filter",
            suggestion="Please rephrase your question.",
            execution_time_ms=10.0,
        )
        assert obs.tool_name == "respond"
        assert obs.blocked_by == "content_filter"
        assert obs.suggestion == "Please rephrase your question."
        assert obs.is_success is False
        assert obs.is_blocked is True

    def test_observation_with_complex_result(self):
        """Test observation with complex nested result."""
        result = {
            "documents": [
                {"id": 1, "content": "Doc 1", "score": 0.95},
                {"id": 2, "content": "Doc 2", "score": 0.85},
            ],
            "metadata": {"total": 2, "query_time_ms": 50},
        }
        obs = AgentObservation(
            tool_name="kb_search",
            result=result,
            execution_time_ms=100.0,
        )
        assert len(obs.result["documents"]) == 2
        assert obs.result["documents"][0]["score"] == 0.95

    def test_observation_serialization(self):
        """Test observation can be serialized to dict."""
        obs = AgentObservation(
            tool_name="kb_search",
            result={"content": "test"},
            execution_time_ms=100.0,
        )
        data = obs.model_dump()
        assert data["tool_name"] == "kb_search"
        assert data["result"]["content"] == "test"
        assert data["error"] is None

    def test_observation_from_dict(self):
        """Test observation can be created from dict."""
        data = {
            "tool_name": "kb_search",
            "result": {"content": "test"},
            "error": None,
            "blocked_by": None,
            "suggestion": None,
            "execution_time_ms": 100.0,
        }
        obs = AgentObservation(**data)
        assert obs.tool_name == "kb_search"
        assert obs.is_success is True

    def test_default_execution_time(self):
        """Test default execution time is 0."""
        obs = AgentObservation(tool_name="test")
        assert obs.execution_time_ms == 0.0

    def test_observation_with_none_result(self):
        """Test observation with explicit None result."""
        obs = AgentObservation(tool_name="test", result=None)
        assert obs.result is None
        assert obs.is_success is True  # No error, no block = success
