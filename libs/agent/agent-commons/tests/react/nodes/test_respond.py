"""Tests for base respond node."""

import pytest
from agent_commons.react.nodes.respond import base_respond_node, _generate_fallback


class TestBaseRespondNode:
    """Tests for base_respond_node function."""

    @pytest.mark.asyncio
    async def test_returns_existing_answer(self):
        """Test that existing final_answer is returned."""
        state = {
            "final_answer": "The answer is 42",
            "hints_given": 0,
            "metadata": {},
        }
        updates = await base_respond_node(state)
        assert updates["final_answer"] == "The answer is 42"
        assert updates["is_complete"] is True

    @pytest.mark.asyncio
    async def test_generates_fallback_when_no_answer(self):
        """Test fallback generation when no answer."""
        state = {
            "final_answer": "",
            "hints_given": 0,
            "metadata": {},
            "kb_results": [{"content": "KB content here"}],
        }
        updates = await base_respond_node(state)
        assert "KB content here" in updates["final_answer"]

    @pytest.mark.asyncio
    async def test_applies_formatters(self):
        """Test that formatters are applied."""
        def uppercase_formatter(text: str) -> str:
            return text.upper()

        state = {
            "final_answer": "hello world",
            "hints_given": 0,
            "metadata": {},
        }
        updates = await base_respond_node(state, formatters=[uppercase_formatter])
        assert updates["final_answer"] == "HELLO WORLD"

    @pytest.mark.asyncio
    async def test_applies_multiple_formatters(self):
        """Test that multiple formatters are applied in order."""
        def add_prefix(text: str) -> str:
            return f"PREFIX: {text}"

        def add_suffix(text: str) -> str:
            return f"{text} :SUFFIX"

        state = {
            "final_answer": "content",
            "hints_given": 0,
            "metadata": {},
        }
        updates = await base_respond_node(
            state, formatters=[add_prefix, add_suffix]
        )
        assert updates["final_answer"] == "PREFIX: content :SUFFIX"

    @pytest.mark.asyncio
    async def test_increments_hints_on_hint_request(self):
        """Test that hints are incremented for hint requests."""
        state = {
            "final_answer": "Here's a hint",
            "hints_given": 1,
            "metadata": {"is_hint_request": True},
        }
        updates = await base_respond_node(state)
        assert updates["hints_given"] == 2

    @pytest.mark.asyncio
    async def test_does_not_increment_hints_for_normal_request(self):
        """Test that hints are not incremented for normal requests."""
        state = {
            "final_answer": "Normal answer",
            "hints_given": 1,
            "metadata": {},
        }
        updates = await base_respond_node(state)
        assert updates["hints_given"] == 1

    @pytest.mark.asyncio
    async def test_tracks_latency(self):
        """Test that latency is tracked."""
        state = {
            "final_answer": "Answer",
            "hints_given": 0,
            "metadata": {},
            "latency_respond_ms": 0.0,
        }
        updates = await base_respond_node(state)
        assert "latency_respond_ms" in updates
        assert updates["latency_respond_ms"] > 0

    @pytest.mark.asyncio
    async def test_custom_fallback_message(self):
        """Test custom fallback message."""
        state = {
            "final_answer": "",
            "hints_given": 0,
            "metadata": {},
        }
        custom_fallback = "Custom fallback message"
        updates = await base_respond_node(state, fallback_message=custom_fallback)
        assert updates["final_answer"] == custom_fallback

    @pytest.mark.asyncio
    async def test_formatter_error_handling(self):
        """Test that formatter errors are handled gracefully."""
        def bad_formatter(text: str) -> str:
            raise ValueError("Formatter failed")

        state = {
            "final_answer": "Answer",
            "hints_given": 0,
            "metadata": {},
        }
        # Should not raise, just log warning
        updates = await base_respond_node(state, formatters=[bad_formatter])
        # Original answer should be preserved
        assert updates["final_answer"] == "Answer"


class TestGenerateFallback:
    """Tests for _generate_fallback function."""

    def test_uses_kb_results(self):
        """Test fallback from kb_results."""
        state = {
            "kb_results": [
                {"content": "First KB result"},
                {"content": "Second KB result"},
            ],
        }
        fallback = _generate_fallback(state, "default")
        assert "First KB result" in fallback
        assert "Second KB result" in fallback

    def test_uses_observations_kb_results(self):
        """Test fallback from observations with kb_search results."""
        state = {
            "kb_results": [],
            "observations": [
                {
                    "tool_name": "kb_search",
                    "result": [{"content": "Observation KB result"}]
                }
            ],
        }
        fallback = _generate_fallback(state, "default")
        assert "Observation KB result" in fallback

    def test_uses_kb_context(self):
        """Test fallback from kb_context."""
        state = {
            "kb_results": [],
            "observations": [],
            "kb_context": "A" * 100,  # Sufficient length
        }
        fallback = _generate_fallback(state, "default")
        assert "A" * 50 in fallback

    def test_uses_thoughts(self):
        """Test fallback from thoughts."""
        state = {
            "kb_results": [],
            "observations": [],
            "kb_context": "",
            "thoughts": ["First thought", "Last thought"],
        }
        fallback = _generate_fallback(state, "default")
        assert "Last thought" in fallback

    def test_uses_error_message(self):
        """Test fallback from error."""
        state = {
            "kb_results": [],
            "observations": [],
            "kb_context": "",
            "thoughts": [],
            "error": "Something went wrong",
        }
        fallback = _generate_fallback(state, "default")
        assert "Something went wrong" in fallback

    def test_returns_default_message(self):
        """Test that default message is returned when nothing available."""
        state = {}
        fallback = _generate_fallback(state, "My default message")
        assert fallback == "My default message"

    def test_handles_dict_kb_result(self):
        """Test handling of dict in observations result."""
        state = {
            "kb_results": [],
            "observations": [
                {
                    "tool_name": "kb_search",
                    "result": {"content": "Dict result content"}
                }
            ],
        }
        fallback = _generate_fallback(state, "default")
        assert "Dict result content" in fallback

    def test_handles_string_kb_result(self):
        """Test handling of string result."""
        state = {
            "kb_results": ["String result 1", "String result 2"],
        }
        fallback = _generate_fallback(state, "default")
        assert "String result 1" in fallback
