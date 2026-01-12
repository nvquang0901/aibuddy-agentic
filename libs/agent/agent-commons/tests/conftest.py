"""Shared fixtures for agent-commons tests."""

import pytest
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def mock_llm_core():
    """Create a mock LLM core instance."""
    mock = MagicMock()
    mock.initialize = AsyncMock()
    mock.close = AsyncMock()
    mock.chat = AsyncMock(return_value="Test response")
    return mock


@pytest.fixture
def mock_mcp_manager():
    """Create a mock MCP manager instance."""
    mock = MagicMock()
    mock.register_server = AsyncMock()
    mock.disconnect_all = AsyncMock()
    mock.call_tool = AsyncMock(return_value={"result": "test"})
    return mock


@pytest.fixture
def mock_memory_manager():
    """Create a mock memory manager instance."""
    mock = MagicMock()
    mock.start = AsyncMock()
    mock.stop = AsyncMock()
    mock.get_context = AsyncMock(return_value={})
    mock.save_observation = AsyncMock()
    return mock


@pytest.fixture
def sample_config():
    """Create a sample agent configuration."""
    from agent_commons import BaseAgentConfig

    return BaseAgentConfig(
        subject_code="test",
        subject_name="Test Agent",
        qdrant_subject="test",
        kb_id=1,
        port=8010,
    )


@pytest.fixture
def sample_query_request():
    """Create a sample query request."""
    return {
        "query": "What is the meaning of life?",
        "session_id": "test-session-123",
        "user_id": "user-456",
        "grade": 10,
        "kb_id": 40,
    }


@pytest.fixture
def sample_react_response_with_action():
    """Sample ReAct response with action."""
    return """Thought: I need to search the knowledge base for information.
Action: kb_search
Action Input: {"query": "meaning of life", "kb_id": 40}"""


@pytest.fixture
def sample_react_response_with_answer():
    """Sample ReAct response with final answer."""
    return """Thought: I have enough information to answer the question.
Final Answer: The meaning of life is to find purpose and happiness."""
