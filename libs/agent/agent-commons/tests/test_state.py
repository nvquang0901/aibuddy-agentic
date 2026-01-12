"""Tests for agent_commons.state module."""

import pytest
from typing import get_type_hints

from agent_commons.state import BaseLoopState, create_base_state, merge_state_updates


class TestBaseLoopState:
    """Tests for BaseLoopState TypedDict."""

    def test_create_empty_state(self):
        """Test creating empty state."""
        state: BaseLoopState = {}
        assert state == {}

    def test_create_with_required_fields(self):
        """Test creating state with common fields."""
        state: BaseLoopState = {
            "query": "What is photosynthesis?",
            "session_id": "session-123",
            "grade": 10,
        }
        assert state["query"] == "What is photosynthesis?"
        assert state["session_id"] == "session-123"
        assert state["grade"] == 10

    def test_state_has_context_field(self):
        """Test state has context field for dependencies."""
        from unittest.mock import MagicMock

        mock_context = MagicMock()
        state: BaseLoopState = {"context": mock_context}
        assert state["context"] is mock_context

    def test_state_has_react_fields(self):
        """Test state has ReAct loop fields."""
        state: BaseLoopState = {
            "current_iteration": 2,
            "max_iterations": 10,
            "thoughts": ["Thought 1", "Thought 2"],
            "actions": [{"action": "kb_search"}],
            "observations": [{"result": "found"}],
        }
        assert state["current_iteration"] == 2
        assert len(state["thoughts"]) == 2
        assert len(state["actions"]) == 1

    def test_state_has_output_fields(self):
        """Test state has output fields."""
        state: BaseLoopState = {
            "final_answer": "The answer is 42",
            "is_complete": True,
            "error": None,
        }
        assert state["final_answer"] == "The answer is 42"
        assert state["is_complete"] is True

    def test_state_has_metrics_fields(self):
        """Test state has metrics fields."""
        state: BaseLoopState = {
            "total_tokens": 500,
            "latency_reason_ms": 150.5,
            "latency_observe_ms": 50.2,
            "latency_execute_ms": 200.0,
            "latency_llm_ms": 120.0,
        }
        assert state["total_tokens"] == 500
        assert state["latency_reason_ms"] == 150.5


class TestCreateBaseState:
    """Tests for create_base_state function."""

    def test_create_minimal_state(self):
        """Test creating state with minimal arguments."""
        state = create_base_state(query="Hello")

        assert state["query"] == "Hello"
        assert state["normalized_query"] == "Hello"
        assert state["session_id"] == ""
        assert state["grade"] == 12  # default

    def test_create_with_all_args(self):
        """Test creating state with all arguments."""
        state = create_base_state(
            query="Test query",
            session_id="session-456",
            grade=8,
            kb_id=42,
            max_iterations=5,
            max_hints=4,
        )

        assert state["query"] == "Test query"
        assert state["session_id"] == "session-456"
        assert state["grade"] == 8
        assert state["kb_id"] == 42
        assert state["max_iterations"] == 5
        assert state["max_hints"] == 4

    def test_create_initializes_react_state(self):
        """Test that ReAct state is properly initialized."""
        state = create_base_state(query="Test")

        assert state["current_iteration"] == 0
        assert state["thoughts"] == []
        assert state["actions"] == []
        assert state["observations"] == []

    def test_create_initializes_output_state(self):
        """Test that output state is properly initialized."""
        state = create_base_state(query="Test")

        assert state["final_answer"] is None
        assert state["is_complete"] is False
        assert state["error"] is None

    def test_create_initializes_metrics(self):
        """Test that metrics are initialized to zero."""
        state = create_base_state(query="Test")

        assert state["total_tokens"] == 0
        assert state["latency_reason_ms"] == 0.0
        assert state["latency_observe_ms"] == 0.0
        assert state["latency_execute_ms"] == 0.0
        assert state["latency_llm_ms"] == 0.0

    def test_create_with_kwargs(self):
        """Test creating state with additional kwargs."""
        state = create_base_state(
            query="Test",
            user_id="user-123",
            hints_given=2,
            metadata={"custom": "value"},
        )

        assert state["user_id"] == "user-123"
        assert state["hints_given"] == 2
        assert state["metadata"]["custom"] == "value"

    def test_create_with_context(self):
        """Test creating state with context."""
        from unittest.mock import MagicMock

        mock_context = MagicMock()
        state = create_base_state(query="Test", context=mock_context)

        assert state["context"] is mock_context


class TestMergeStateUpdates:
    """Tests for merge_state_updates function."""

    def test_merge_single_field(self):
        """Test merging single field update."""
        state = create_base_state(query="Original")
        updated = merge_state_updates(state, {"query": "Updated"})

        assert updated["query"] == "Updated"
        assert state["query"] == "Original"  # Original unchanged

    def test_merge_multiple_fields(self):
        """Test merging multiple field updates."""
        state = create_base_state(query="Test")
        updated = merge_state_updates(state, {
            "current_iteration": 3,
            "final_answer": "The answer",
            "is_complete": True,
        })

        assert updated["current_iteration"] == 3
        assert updated["final_answer"] == "The answer"
        assert updated["is_complete"] is True

    def test_merge_preserves_other_fields(self):
        """Test that merge preserves unmodified fields."""
        state = create_base_state(
            query="Test",
            session_id="session-123",
            grade=10,
        )
        updated = merge_state_updates(state, {"grade": 11})

        assert updated["query"] == "Test"
        assert updated["session_id"] == "session-123"
        assert updated["grade"] == 11

    def test_merge_with_list_field(self):
        """Test merging list fields."""
        state = create_base_state(query="Test")
        updated = merge_state_updates(state, {
            "thoughts": ["First thought", "Second thought"],
        })

        assert len(updated["thoughts"]) == 2
        assert updated["thoughts"][0] == "First thought"

    def test_merge_with_dict_field(self):
        """Test merging dict fields."""
        state = create_base_state(query="Test")
        updated = merge_state_updates(state, {
            "metadata": {"key": "value", "nested": {"a": 1}},
        })

        assert updated["metadata"]["key"] == "value"
        assert updated["metadata"]["nested"]["a"] == 1


class TestBaseLoopStateExtension:
    """Tests for extending BaseLoopState."""

    def test_extend_with_custom_fields(self):
        """Test extending BaseLoopState with custom fields."""
        from typing import TypedDict

        class SDLoopState(BaseLoopState):
            age_group: str
            topic_category: str
            sensitivity_level: str

        state: SDLoopState = {
            "query": "Test",
            "age_group": "12-14",
            "topic_category": "safety",
            "sensitivity_level": "medium",
        }

        assert state["age_group"] == "12-14"
        assert state["topic_category"] == "safety"

    def test_extend_state_compatible_with_base(self):
        """Test that extended state is compatible with base functions."""
        from typing import TypedDict

        class ExtendedState(BaseLoopState):
            custom_field: str

        # Create base state and add custom field
        base = create_base_state(query="Test")
        base["custom_field"] = "custom value"  # type: ignore

        # Merge should still work
        updated = merge_state_updates(base, {"query": "Updated"})
        assert updated["query"] == "Updated"
