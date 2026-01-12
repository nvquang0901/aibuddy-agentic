"""Tests for decomposed state TypedDict groups.

Tests the state decomposition structure and compatibility.
"""

import pytest
from typing import get_type_hints

from agent_commons.react.state import (
    # Decomposed state groups
    SessionState,
    QueryState,
    IntentState,
    KBState,
    ReActLoopState,
    ToolState,
    HintState,
    OutputState,
    MetricsState,
    ContextState,
    # Composite state
    BaseLoopState,
    # Factory functions
    create_base_state,
    merge_state_updates,
)


class TestSessionState:
    """Tests for SessionState."""

    def test_required_fields(self):
        """Test that SessionState has required fields."""
        state: SessionState = {
            "session_id": "test-123",
            "query": "What is AI?",
        }
        assert state["session_id"] == "test-123"
        assert state["query"] == "What is AI?"

    def test_type_hints(self):
        """Test that type hints are correct."""
        hints = get_type_hints(SessionState)
        assert "session_id" in hints
        assert "query" in hints
        assert hints["session_id"] == str
        assert hints["query"] == str


class TestQueryState:
    """Tests for QueryState."""

    def test_optional_fields(self):
        """Test that QueryState fields are optional."""
        state: QueryState = {}
        assert state == {}

        state_with_grade: QueryState = {"grade": 8}
        assert state_with_grade["grade"] == 8

    def test_all_fields(self):
        """Test all QueryState fields."""
        state: QueryState = {
            "normalized_query": "what is ai",
            "grade": 10,
            "user_id": "user-456",
        }
        assert state["normalized_query"] == "what is ai"
        assert state["grade"] == 10
        assert state["user_id"] == "user-456"


class TestIntentState:
    """Tests for IntentState."""

    def test_intent_fields(self):
        """Test intent state fields."""
        state: IntentState = {
            "intent": "question_answering",
            "intent_confidence": 0.95,
        }
        assert state["intent"] == "question_answering"
        assert state["intent_confidence"] == 0.95


class TestKBState:
    """Tests for KBState."""

    def test_kb_fields(self):
        """Test KB state fields."""
        state: KBState = {
            "kb_id": 40,
            "kb_results": [{"content": "AI is...", "score": 0.9}],
            "kb_context": "From knowledge base: AI is...",
        }
        assert state["kb_id"] == 40
        assert len(state["kb_results"]) == 1
        assert state["kb_context"].startswith("From knowledge base")


class TestReActLoopState:
    """Tests for ReActLoopState."""

    def test_react_loop_fields(self):
        """Test ReAct loop state fields."""
        state: ReActLoopState = {
            "current_iteration": 2,
            "max_iterations": 10,
            "thoughts": ["Need to search KB", "Found relevant info"],
            "actions": [{"tool": "kb_search", "args": {"query": "AI"}}],
            "observations": [{"result": "AI is artificial intelligence"}],
        }
        assert state["current_iteration"] == 2
        assert len(state["thoughts"]) == 2
        assert len(state["actions"]) == 1


class TestToolState:
    """Tests for ToolState."""

    def test_tool_fields(self):
        """Test tool state fields."""
        state: ToolState = {
            "available_tools": [
                {"name": "kb_search", "description": "Search knowledge base"}
            ],
            "tool_descriptions": "- kb_search: Search knowledge base",
        }
        assert len(state["available_tools"]) == 1
        assert "kb_search" in state["tool_descriptions"]


class TestHintState:
    """Tests for HintState."""

    def test_hint_fields(self):
        """Test hint state fields."""
        state: HintState = {
            "hints_given": 2,
            "max_hints": 3,
        }
        assert state["hints_given"] == 2
        assert state["max_hints"] == 3


class TestOutputState:
    """Tests for OutputState."""

    def test_output_fields(self):
        """Test output state fields."""
        state: OutputState = {
            "final_answer": "AI is artificial intelligence.",
            "is_complete": True,
            "error": None,
        }
        assert state["final_answer"] is not None
        assert state["is_complete"] is True
        assert state["error"] is None


class TestMetricsState:
    """Tests for MetricsState."""

    def test_metrics_fields(self):
        """Test metrics state fields."""
        state: MetricsState = {
            "total_tokens": 1500,
            "latency_reason_ms": 150.5,
            "latency_observe_ms": 50.2,
            "latency_execute_ms": 100.3,
            "latency_llm_ms": 200.0,
        }
        assert state["total_tokens"] == 1500
        assert state["latency_reason_ms"] == 150.5


class TestContextState:
    """Tests for ContextState."""

    def test_context_fields(self):
        """Test context state fields."""
        class MockContext:
            pass

        state: ContextState = {
            "context": MockContext(),
            "metadata": {"class_num": 5, "subject": "ttnt"},
        }
        assert state["context"] is not None
        assert state["metadata"]["class_num"] == 5


class TestBaseLoopState:
    """Tests for composite BaseLoopState."""

    def test_inherits_all_groups(self):
        """Test that BaseLoopState inherits all state groups."""
        state: BaseLoopState = {
            # SessionState
            "session_id": "test-123",
            "query": "What is AI?",
            # QueryState
            "normalized_query": "what is ai",
            "grade": 10,
            # IntentState
            "intent": "question_answering",
            "intent_confidence": 0.9,
            # KBState
            "kb_id": 40,
            "kb_results": [],
            # ReActLoopState
            "current_iteration": 0,
            "max_iterations": 10,
            # ToolState
            "available_tools": [],
            # HintState
            "hints_given": 0,
            "max_hints": 3,
            # OutputState
            "is_complete": False,
            # MetricsState
            "total_tokens": 0,
            # ContextState
            "metadata": {},
        }
        assert state["session_id"] == "test-123"
        assert state["grade"] == 10
        assert state["intent"] == "question_answering"
        assert state["kb_id"] == 40


class TestCreateBaseState:
    """Tests for create_base_state factory function."""

    def test_creates_minimal_state(self):
        """Test creating state with minimal args."""
        state = create_base_state(query="What is AI?")

        assert state["query"] == "What is AI?"
        assert state["session_id"] == ""
        assert state["grade"] == 12
        assert state["kb_id"] == 10
        assert state["current_iteration"] == 0
        assert state["is_complete"] is False

    def test_creates_state_with_custom_values(self):
        """Test creating state with custom values."""
        state = create_base_state(
            query="What is AI?",
            session_id="sess-123",
            grade=8,
            kb_id=40,
            max_iterations=5,
            max_hints=2,
        )

        assert state["session_id"] == "sess-123"
        assert state["grade"] == 8
        assert state["kb_id"] == 40
        assert state["max_iterations"] == 5
        assert state["max_hints"] == 2

    def test_creates_state_with_kwargs(self):
        """Test creating state with additional kwargs."""
        state = create_base_state(
            query="What is AI?",
            user_id="user-456",
            hints_given=1,
            metadata={"subject": "sd"},
        )

        assert state["user_id"] == "user-456"
        assert state["hints_given"] == 1
        assert state["metadata"]["subject"] == "sd"


class TestMergeStateUpdates:
    """Tests for merge_state_updates function."""

    def test_merges_updates(self):
        """Test merging updates into state."""
        state = create_base_state(query="What is AI?")
        updated = merge_state_updates(state, {
            "current_iteration": 1,
            "thoughts": ["Need to search KB"],
            "is_complete": False,
        })

        assert updated["current_iteration"] == 1
        assert updated["thoughts"] == ["Need to search KB"]
        assert updated["query"] == "What is AI?"  # Original preserved

    def test_overwrites_existing_values(self):
        """Test that merge overwrites existing values."""
        state = create_base_state(query="What is AI?", grade=10)
        updated = merge_state_updates(state, {"grade": 12})

        assert updated["grade"] == 12


class TestStateImports:
    """Tests for state import paths."""

    def test_import_from_react(self):
        """Test that states can be imported from react module."""
        from agent_commons.react import (
            SessionState,
            QueryState,
            IntentState,
            KBState,
            ReActLoopState,
            ToolState,
            HintState,
            OutputState,
            MetricsState,
            ContextState,
            BaseLoopState,
            create_base_state,
            merge_state_updates,
        )
        assert SessionState is not None
        assert BaseLoopState is not None
        assert create_base_state is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
