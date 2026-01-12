"""Tests for base observe node."""

import pytest
from agent_commons.react.nodes.observe import base_observe_node


class TestBaseObserveNode:
    """Tests for base_observe_node function."""

    @pytest.mark.asyncio
    async def test_increments_iteration(self):
        """Test that iteration counter is incremented."""
        state = {
            "current_iteration": 0,
            "max_iterations": 10,
            "observations": [],
        }
        updates = await base_observe_node(state)
        assert updates["current_iteration"] == 1

    @pytest.mark.asyncio
    async def test_tracks_latency(self):
        """Test that latency is tracked."""
        state = {
            "current_iteration": 0,
            "max_iterations": 10,
            "latency_observe_ms": 0.0,
        }
        updates = await base_observe_node(state)
        assert "latency_observe_ms" in updates
        assert updates["latency_observe_ms"] > 0

    @pytest.mark.asyncio
    async def test_accumulates_latency(self):
        """Test that latency accumulates."""
        state = {
            "current_iteration": 0,
            "max_iterations": 10,
            "latency_observe_ms": 100.0,
        }
        updates = await base_observe_node(state)
        assert updates["latency_observe_ms"] > 100.0

    @pytest.mark.asyncio
    async def test_handles_successful_observation(self):
        """Test handling of successful observation."""
        state = {
            "current_iteration": 0,
            "max_iterations": 10,
            "observations": [
                {"tool_name": "kb_search", "result": {"content": "data"}, "error": None}
            ],
        }
        updates = await base_observe_node(state)
        assert updates["current_iteration"] == 1

    @pytest.mark.asyncio
    async def test_handles_error_observation(self):
        """Test handling of observation with error."""
        state = {
            "current_iteration": 0,
            "max_iterations": 10,
            "observations": [
                {"tool_name": "kb_search", "error": "Connection timeout"}
            ],
        }
        updates = await base_observe_node(state)
        # Should still increment iteration
        assert updates["current_iteration"] == 1

    @pytest.mark.asyncio
    async def test_handles_blocked_observation(self):
        """Test handling of blocked observation."""
        state = {
            "current_iteration": 0,
            "max_iterations": 10,
            "observations": [
                {"tool_name": "respond", "blocked_by": "content_filter"}
            ],
        }
        updates = await base_observe_node(state)
        assert updates["current_iteration"] == 1

    @pytest.mark.asyncio
    async def test_handles_empty_observations(self):
        """Test handling of empty observations list."""
        state = {
            "current_iteration": 2,
            "max_iterations": 10,
            "observations": [],
        }
        updates = await base_observe_node(state)
        assert updates["current_iteration"] == 3

    @pytest.mark.asyncio
    async def test_default_max_iterations(self):
        """Test default max_iterations value."""
        state = {
            "current_iteration": 0,
            # No max_iterations - should use default of 10
        }
        updates = await base_observe_node(state)
        assert updates["current_iteration"] == 1
