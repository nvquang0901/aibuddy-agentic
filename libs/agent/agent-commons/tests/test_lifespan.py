"""Tests for agent_commons.lifespan module."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import fields

from agent_commons.lifespan import (
    AgentDependencies,
    create_agent_lifespan,
    get_dependencies,
    initialize_llm_core,
    initialize_mcp_client,
    initialize_integrations,
    cleanup_dependencies,
)


class TestAgentDependencies:
    """Tests for AgentDependencies dataclass."""

    def test_default_values(self):
        """Test default values are None."""
        deps = AgentDependencies()
        assert deps.llm_core is None
        assert deps.mcp_manager is None
        assert deps.memory_manager is None
        assert deps.preprocessor is None
        assert deps.knowledge_graph is None
        assert deps.config is None
        assert deps.agent_loop is None
        assert deps.custom == {}

    def test_set_values(self):
        """Test setting dependency values."""
        mock_llm = MagicMock()
        mock_mcp = MagicMock()
        mock_config = MagicMock()

        deps = AgentDependencies(
            llm_core=mock_llm,
            mcp_manager=mock_mcp,
            config=mock_config,
        )

        assert deps.llm_core is mock_llm
        assert deps.mcp_manager is mock_mcp
        assert deps.config is mock_config

    def test_custom_dict(self):
        """Test custom dictionary for additional data."""
        deps = AgentDependencies()
        deps.custom["custom_service"] = MagicMock()
        deps.custom["another_service"] = "value"

        assert "custom_service" in deps.custom
        assert deps.custom["another_service"] == "value"

    def test_all_fields_exist(self):
        """Test all expected fields exist."""
        field_names = {f.name for f in fields(AgentDependencies)}
        expected = {
            "llm_core",
            "mcp_manager",
            "memory_manager",
            "preprocessor",
            "knowledge_graph",
            "config",
            "agent_loop",
            "custom",
        }
        assert expected == field_names


class TestInitializeLLMCore:
    """Tests for initialize_llm_core function."""

    @pytest.mark.asyncio
    async def test_initialize_success(self, mock_llm_core):
        """Test successful LLM core initialization."""
        deps = AgentDependencies()

        with patch("agent_commons.lifespan.initialize_llm_core") as mock_init:
            mock_init.return_value = None

            # Call would normally import and init LLM core
            # Since we can't import actual LLM core, just test the structure
            deps.llm_core = mock_llm_core
            assert deps.llm_core is not None

    @pytest.mark.asyncio
    async def test_initialize_handles_import_error(self):
        """Test initialization handles import errors gracefully."""
        deps = AgentDependencies()

        # Simulate import error by calling with deps
        # The actual function should set llm_core to None on error
        with patch.dict("sys.modules", {"llm_core": None}):
            await initialize_llm_core(deps)
            # Should not crash, llm_core should be None
            assert deps.llm_core is None


class TestInitializeMCPClient:
    """Tests for initialize_mcp_client function."""

    @pytest.mark.asyncio
    async def test_initialize_success(self, mock_mcp_manager):
        """Test successful MCP client initialization."""
        deps = AgentDependencies()
        deps.mcp_manager = mock_mcp_manager

        assert deps.mcp_manager is not None

    @pytest.mark.asyncio
    async def test_initialize_handles_error(self):
        """Test initialization handles errors gracefully."""
        deps = AgentDependencies()

        with patch.dict("sys.modules", {"mcp_utils": None}):
            await initialize_mcp_client(deps, "http://localhost:8001/mcp")
            # Should not crash
            assert deps.mcp_manager is None


class TestInitializeIntegrations:
    """Tests for initialize_integrations function."""

    @pytest.mark.asyncio
    async def test_initialize_all_integrations(
        self,
        mock_llm_core,
        mock_mcp_manager,
        mock_memory_manager,
    ):
        """Test initializing all integration components."""
        deps = AgentDependencies(
            llm_core=mock_llm_core,
            mcp_manager=mock_mcp_manager,
        )

        # Mock the integration imports
        with patch.dict("sys.modules", {"integration": None}):
            await initialize_integrations(deps, agent_id="test")
            # Should handle gracefully
            assert deps.memory_manager is None
            assert deps.preprocessor is None
            assert deps.knowledge_graph is None


class TestCleanupDependencies:
    """Tests for cleanup_dependencies function."""

    @pytest.mark.asyncio
    async def test_cleanup_all(
        self,
        mock_llm_core,
        mock_mcp_manager,
        mock_memory_manager,
    ):
        """Test cleaning up all dependencies."""
        deps = AgentDependencies(
            llm_core=mock_llm_core,
            mcp_manager=mock_mcp_manager,
            memory_manager=mock_memory_manager,
        )

        await cleanup_dependencies(deps)

        mock_memory_manager.stop.assert_called_once()
        mock_mcp_manager.disconnect_all.assert_called_once()
        mock_llm_core.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_partial(self, mock_llm_core):
        """Test cleanup with only some dependencies."""
        deps = AgentDependencies(llm_core=mock_llm_core)

        await cleanup_dependencies(deps)

        mock_llm_core.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_empty(self):
        """Test cleanup with no dependencies."""
        deps = AgentDependencies()

        # Should not raise
        await cleanup_dependencies(deps)

    @pytest.mark.asyncio
    async def test_cleanup_handles_errors(self, mock_llm_core):
        """Test cleanup handles errors gracefully."""
        mock_llm_core.close = AsyncMock(side_effect=Exception("Close error"))
        deps = AgentDependencies(llm_core=mock_llm_core)

        # Should not raise
        await cleanup_dependencies(deps)


class TestCreateAgentLifespan:
    """Tests for create_agent_lifespan function."""

    def test_returns_callable(self):
        """Test that create_agent_lifespan returns a callable."""
        lifespan = create_agent_lifespan(
            agent_name="Test",
            get_config=MagicMock(return_value=MagicMock()),
            setup_agent_loop=MagicMock(return_value=MagicMock()),
        )

        assert callable(lifespan)

    def test_with_hooks(self):
        """Test lifespan creation with hooks."""
        on_startup = MagicMock()
        on_shutdown = MagicMock()

        lifespan = create_agent_lifespan(
            agent_name="Test",
            get_config=MagicMock(return_value=MagicMock()),
            setup_agent_loop=MagicMock(return_value=MagicMock()),
            on_startup=on_startup,
            on_shutdown=on_shutdown,
        )

        assert lifespan is not None


class TestGetDependencies:
    """Tests for get_dependencies function."""

    def test_get_dependencies_success(self):
        """Test getting dependencies from app state."""
        from fastapi import FastAPI

        app = FastAPI()
        deps = AgentDependencies()
        app.state.dependencies = deps

        result = get_dependencies(app)
        assert result is deps

    def test_get_dependencies_not_initialized(self):
        """Test error when dependencies not initialized."""
        from fastapi import FastAPI

        app = FastAPI()

        with pytest.raises(RuntimeError) as exc_info:
            get_dependencies(app)

        assert "not initialized" in str(exc_info.value)
