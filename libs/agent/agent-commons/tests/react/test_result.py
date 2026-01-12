"""Tests for BaseAgentResult dataclass."""

import pytest
from dataclasses import asdict
from agent_commons.react import BaseAgentResult


class TestBaseAgentResult:
    """Tests for BaseAgentResult dataclass."""

    def test_minimal_result(self):
        """Test creating result with only required fields."""
        result = BaseAgentResult(
            answer="The answer is 42",
            iterations=1,
            total_tokens=100,
        )
        assert result.answer == "The answer is 42"
        assert result.iterations == 1
        assert result.total_tokens == 100
        assert result.execution_time_ms == 0.0
        assert result.thoughts == []
        assert result.actions == []
        assert result.observations == []
        assert result.intent == ""
        assert result.error is None
        assert result.success is True
        assert result.failed is False

    def test_successful_result(self):
        """Test result with successful execution."""
        result = BaseAgentResult(
            answer="Successfully found the answer",
            iterations=3,
            total_tokens=500,
            execution_time_ms=2500.5,
            thoughts=["Thinking step 1", "Thinking step 2"],
            actions=[
                {"tool_name": "kb_search", "tool_input": {"query": "test"}},
                {"tool_name": "respond", "tool_input": {}},
            ],
            observations=[
                {"tool_name": "kb_search", "result": {"content": "data"}},
            ],
            intent="question_answering",
        )
        assert result.success is True
        assert result.failed is False
        assert len(result.thoughts) == 2
        assert len(result.actions) == 2
        assert len(result.observations) == 1

    def test_failed_result(self):
        """Test result with error."""
        result = BaseAgentResult(
            answer="",
            iterations=1,
            total_tokens=50,
            error="Connection timeout",
        )
        assert result.success is False
        assert result.failed is True
        assert result.error == "Connection timeout"

    def test_result_with_empty_answer(self):
        """Test that empty answer means not successful."""
        result = BaseAgentResult(
            answer="",
            iterations=5,
            total_tokens=200,
        )
        assert result.success is False  # Empty answer = not successful
        assert result.failed is False   # But no error occurred

    def test_result_with_hints(self):
        """Test result with hints tracking."""
        result = BaseAgentResult(
            answer="Here's a hint",
            iterations=1,
            total_tokens=50,
            hints_given=2,
        )
        assert result.hints_given == 2
        assert result.success is True

    def test_result_with_qa_bank(self):
        """Test result with QA bank usage."""
        result = BaseAgentResult(
            answer="Answer from QA bank",
            iterations=1,
            total_tokens=30,
            qa_bank_used=True,
            qa_bank_reference="QA-12345",
        )
        assert result.qa_bank_used is True
        assert result.qa_bank_reference == "QA-12345"

    def test_result_with_latency_breakdown(self):
        """Test result with latency breakdown."""
        result = BaseAgentResult(
            answer="Answer",
            iterations=2,
            total_tokens=100,
            execution_time_ms=1500.0,
            latency_breakdown={
                "reason_ms": 500.0,
                "execute_ms": 800.0,
                "observe_ms": 100.0,
                "respond_ms": 100.0,
            },
        )
        assert result.latency_breakdown["reason_ms"] == 500.0
        assert result.latency_breakdown["execute_ms"] == 800.0
        assert sum(result.latency_breakdown.values()) == 1500.0

    def test_to_dict(self):
        """Test converting result to dictionary."""
        result = BaseAgentResult(
            answer="Test answer",
            iterations=2,
            total_tokens=150,
            execution_time_ms=1000.0,
            intent="question_answering",
            hints_given=1,
            qa_bank_used=True,
        )
        data = result.to_dict()

        assert data["answer"] == "Test answer"
        assert data["iterations"] == 2
        assert data["total_tokens"] == 150
        assert data["execution_time_ms"] == 1000.0
        assert data["intent"] == "question_answering"
        assert data["hints_given"] == 1
        assert data["qa_bank_used"] is True
        assert data["success"] is True
        assert data["error"] is None

    def test_to_dict_with_error(self):
        """Test to_dict includes error and success=False."""
        result = BaseAgentResult(
            answer="",
            iterations=1,
            total_tokens=10,
            error="Failed to process",
        )
        data = result.to_dict()

        assert data["success"] is False
        assert data["error"] == "Failed to process"

    def test_dataclass_asdict(self):
        """Test standard dataclass asdict works."""
        result = BaseAgentResult(
            answer="Test",
            iterations=1,
            total_tokens=50,
        )
        data = asdict(result)

        assert data["answer"] == "Test"
        assert data["iterations"] == 1
        # Note: asdict doesn't include properties like 'success'

    def test_result_immutability(self):
        """Test that result fields can be modified (dataclass is mutable by default)."""
        result = BaseAgentResult(
            answer="Initial",
            iterations=1,
            total_tokens=50,
        )

        # Dataclasses are mutable by default
        result.answer = "Modified"
        assert result.answer == "Modified"

    def test_default_factory_independence(self):
        """Test that default factory creates independent lists."""
        result1 = BaseAgentResult(answer="A", iterations=1, total_tokens=10)
        result2 = BaseAgentResult(answer="B", iterations=1, total_tokens=10)

        result1.thoughts.append("thought1")

        assert len(result1.thoughts) == 1
        assert len(result2.thoughts) == 0  # Independent list

    def test_result_with_all_fields(self):
        """Test result with all fields populated."""
        result = BaseAgentResult(
            answer="Complete answer",
            iterations=5,
            total_tokens=1000,
            execution_time_ms=5000.0,
            thoughts=["T1", "T2", "T3", "T4", "T5"],
            actions=[{"tool": f"action_{i}"} for i in range(5)],
            observations=[{"result": f"obs_{i}"} for i in range(5)],
            intent="complex_query",
            error=None,
            latency_breakdown={
                "reason_ms": 1000.0,
                "execute_ms": 2000.0,
                "observe_ms": 1000.0,
                "respond_ms": 1000.0,
            },
            hints_given=2,
            qa_bank_used=False,
            qa_bank_reference=None,
        )

        assert result.success is True
        assert len(result.thoughts) == 5
        assert len(result.actions) == 5
        assert len(result.observations) == 5
        assert result.hints_given == 2


class TestBaseAgentResultInheritance:
    """Tests for inheriting from BaseAgentResult."""

    def test_can_inherit(self):
        """Test that BaseAgentResult can be inherited."""
        from dataclasses import dataclass

        @dataclass
        class CustomAgentResult(BaseAgentResult):
            """Custom result with additional fields."""
            custom_field: str = ""
            another_field: int = 0

        result = CustomAgentResult(
            answer="Test",
            iterations=1,
            total_tokens=50,
            custom_field="custom_value",
            another_field=42,
        )

        assert result.answer == "Test"
        assert result.custom_field == "custom_value"
        assert result.another_field == 42
        assert result.success is True

    def test_inherited_to_dict(self):
        """Test that inherited result's to_dict still works for base fields."""
        from dataclasses import dataclass

        @dataclass
        class CustomAgentResult(BaseAgentResult):
            custom_field: str = ""

        result = CustomAgentResult(
            answer="Test",
            iterations=1,
            total_tokens=50,
            custom_field="extra",
        )

        data = result.to_dict()
        assert data["answer"] == "Test"
        assert data["success"] is True
        # Note: to_dict only includes base fields
        assert "custom_field" not in data
