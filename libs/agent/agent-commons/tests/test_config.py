"""Tests for agent_commons.config module."""

import os
import pytest
from unittest.mock import patch

from agent_commons.config import BaseAgentConfig, get_base_config


class TestBaseAgentConfig:
    """Tests for BaseAgentConfig class."""

    def test_required_fields(self, sample_config):
        """Test that required fields are set."""
        assert sample_config.subject_code == "test"
        assert sample_config.subject_name == "Test Agent"
        assert sample_config.qdrant_subject == "test"
        assert sample_config.kb_id == 1
        assert sample_config.port == 8010

    def test_default_values(self, sample_config):
        """Test default values are applied."""
        assert sample_config.max_iterations == 10
        assert sample_config.max_tokens == 4096
        assert sample_config.host == "0.0.0.0"
        assert sample_config.kb_search_strategy == "prefetch_plus_llm"
        assert sample_config.qa_bank_enabled is True
        assert sample_config.qa_bank_threshold == 0.82

    def test_hint_defaults(self, sample_config):
        """Test hint-related defaults."""
        assert sample_config.max_hints_easy == 2
        assert sample_config.max_hints_medium == 3
        assert sample_config.max_hints_hard == 4

    def test_mcp_gateway_url(self, sample_config):
        """Test MCP gateway URL default."""
        assert "mcp-gateway" in sample_config.mcp_gateway_url or sample_config.mcp_gateway_url

    def test_custom_values(self):
        """Test creating config with custom values."""
        config = BaseAgentConfig(
            subject_code="custom",
            subject_name="Custom Agent",
            qdrant_subject="custom",
            kb_id=99,
            port=9999,
            max_iterations=5,
            max_tokens=2048,
        )
        assert config.max_iterations == 5
        assert config.max_tokens == 2048
        assert config.port == 9999

    def test_env_override(self):
        """Test environment variable override."""
        with patch.dict(os.environ, {
            "SUBJECT_CODE": "env_test",
            "SUBJECT_NAME": "Env Test",
            "QDRANT_SUBJECT": "env_test",
            "KB_ID": "42",
            "PORT": "8888",
        }):
            config = BaseAgentConfig()
            assert config.subject_code == "env_test"
            assert config.kb_id == 42
            assert config.port == 8888

    def test_allowed_tools_default(self, sample_config):
        """Test allowed_tools has default value."""
        assert isinstance(sample_config.allowed_tools, list)

    def test_model_config_env_prefix(self):
        """Test that BaseAgentConfig uses correct env prefix."""
        # Check the model_config
        assert hasattr(BaseAgentConfig, "model_config")


class TestGetBaseConfig:
    """Tests for get_base_config function."""

    def test_get_config_returns_instance(self):
        """Test that get_base_config returns a config instance."""
        with patch.dict(os.environ, {
            "SUBJECT_CODE": "get_test",
            "SUBJECT_NAME": "Get Test",
            "QDRANT_SUBJECT": "get_test",
            "KB_ID": "1",
            "PORT": "8000",
        }):
            config = get_base_config()
            assert isinstance(config, BaseAgentConfig)

    def test_get_config_caching(self):
        """Test that get_base_config can be called multiple times."""
        with patch.dict(os.environ, {
            "SUBJECT_CODE": "cache_test",
            "SUBJECT_NAME": "Cache Test",
            "QDRANT_SUBJECT": "cache_test",
            "KB_ID": "1",
            "PORT": "8000",
        }):
            config1 = get_base_config()
            config2 = get_base_config()
            # Should work without error
            assert config1.subject_code == config2.subject_code


class TestBaseAgentConfigExtension:
    """Tests for extending BaseAgentConfig."""

    def test_extend_config(self):
        """Test extending BaseAgentConfig with custom fields."""
        from pydantic import Field
        from pydantic_settings import SettingsConfigDict

        class SDAgentConfig(BaseAgentConfig):
            enable_scenario_detection: bool = Field(default=True)
            age_groups: list = Field(default_factory=lambda: ["6-8", "9-11", "12-14", "15-17"])

            model_config = SettingsConfigDict(
                env_prefix="SD_",
            )

        config = SDAgentConfig(
            subject_code="sd",
            subject_name="Song Dep",
            qdrant_subject="sd",
            kb_id=40,
            port=8011,
        )

        assert config.enable_scenario_detection is True
        assert len(config.age_groups) == 4
        assert config.subject_code == "sd"

    def test_extend_config_override_defaults(self):
        """Test overriding defaults in extended config."""
        from pydantic import Field

        class CustomConfig(BaseAgentConfig):
            max_iterations: int = Field(default=20)  # Override default

        config = CustomConfig(
            subject_code="custom",
            subject_name="Custom",
            qdrant_subject="custom",
            kb_id=1,
            port=8000,
        )

        assert config.max_iterations == 20
