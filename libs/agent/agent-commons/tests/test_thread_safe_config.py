"""Tests for thread-safe configuration.

Tests the ThreadSafeConfigHolder class and related functions.
"""

import threading
import concurrent.futures
import pytest

from agent_commons.utils.config import (
    BaseAgentConfig,
    ThreadSafeConfigHolder,
    get_base_config,
    set_base_config,
    reset_config,
)


class TestThreadSafeConfigHolder:
    """Tests for ThreadSafeConfigHolder class."""

    def setup_method(self):
        """Reset config before each test."""
        ThreadSafeConfigHolder.reset()

    def teardown_method(self):
        """Reset config after each test."""
        ThreadSafeConfigHolder.reset()

    def test_get_returns_same_instance(self):
        """Test that get() returns the same instance on multiple calls."""
        config1 = ThreadSafeConfigHolder.get()
        config2 = ThreadSafeConfigHolder.get()

        assert config1 is config2
        assert isinstance(config1, BaseAgentConfig)

    def test_get_with_custom_class(self):
        """Test that get() can instantiate custom config class."""

        class CustomConfig(BaseAgentConfig):
            custom_field: str = "custom_value"

        config = ThreadSafeConfigHolder.get(CustomConfig)

        assert isinstance(config, CustomConfig)
        assert config.custom_field == "custom_value"

    def test_set_replaces_instance(self):
        """Test that set() replaces the config instance."""
        config1 = ThreadSafeConfigHolder.get()

        new_config = BaseAgentConfig()
        ThreadSafeConfigHolder.set(new_config)

        config2 = ThreadSafeConfigHolder.get()
        assert config2 is new_config
        assert config2 is not config1

    def test_reset_clears_instance(self):
        """Test that reset() clears the config instance."""
        config1 = ThreadSafeConfigHolder.get()
        assert ThreadSafeConfigHolder.is_initialized()

        ThreadSafeConfigHolder.reset()
        assert not ThreadSafeConfigHolder.is_initialized()

        config2 = ThreadSafeConfigHolder.get()
        assert config2 is not config1

    def test_is_initialized(self):
        """Test is_initialized() returns correct status."""
        assert not ThreadSafeConfigHolder.is_initialized()

        ThreadSafeConfigHolder.get()
        assert ThreadSafeConfigHolder.is_initialized()

        ThreadSafeConfigHolder.reset()
        assert not ThreadSafeConfigHolder.is_initialized()

    def test_thread_safety_concurrent_access(self):
        """Test thread safety under concurrent access."""
        results = []
        errors = []

        def get_config_instance():
            try:
                config = ThreadSafeConfigHolder.get()
                results.append(id(config))
            except Exception as e:
                errors.append(e)

        # Create multiple threads accessing config concurrently
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(get_config_instance) for _ in range(100)]
            concurrent.futures.wait(futures)

        # All should succeed
        assert len(errors) == 0

        # All should get the same instance (same id)
        assert len(results) == 100
        assert all(r == results[0] for r in results)

    def test_thread_safety_reset_during_access(self):
        """Test that reset during concurrent access doesn't cause issues."""
        errors = []

        def worker(action):
            try:
                if action == "get":
                    ThreadSafeConfigHolder.get()
                elif action == "reset":
                    ThreadSafeConfigHolder.reset()
            except Exception as e:
                errors.append(e)

        # Mix of get and reset operations
        actions = ["get"] * 50 + ["reset"] * 10

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(worker, action) for action in actions]
            concurrent.futures.wait(futures)

        # No exceptions should occur
        assert len(errors) == 0


class TestBackwardCompatibleFunctions:
    """Tests for backward-compatible get_base_config/set_base_config functions."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def teardown_method(self):
        """Reset config after each test."""
        reset_config()

    def test_get_base_config_returns_instance(self):
        """Test get_base_config() returns a BaseAgentConfig instance."""
        config = get_base_config()

        assert isinstance(config, BaseAgentConfig)

    def test_get_base_config_is_singleton(self):
        """Test get_base_config() returns same instance."""
        config1 = get_base_config()
        config2 = get_base_config()

        assert config1 is config2

    def test_set_base_config_replaces(self):
        """Test set_base_config() replaces the config."""
        config1 = get_base_config()

        new_config = BaseAgentConfig()
        set_base_config(new_config)

        config2 = get_base_config()
        assert config2 is new_config

    def test_reset_config_clears(self):
        """Test reset_config() clears the config."""
        config1 = get_base_config()
        reset_config()
        config2 = get_base_config()

        assert config2 is not config1


class TestConfigValues:
    """Tests for config default values."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def teardown_method(self):
        """Reset config after each test."""
        reset_config()

    def test_default_values(self):
        """Test that default values are set correctly."""
        config = get_base_config()

        assert config.max_iterations == 10
        assert config.max_tokens == 4096
        assert config.kb_id == 10
        assert config.host == "0.0.0.0"
        assert config.port == 8000

    def test_get_max_hints_for_difficulty(self):
        """Test get_max_hints_for_difficulty() method."""
        config = get_base_config()

        assert config.get_max_hints_for_difficulty("easy") == 2
        assert config.get_max_hints_for_difficulty("medium") == 3
        assert config.get_max_hints_for_difficulty("hard") == 4
        assert config.get_max_hints_for_difficulty("unknown") == 3  # default


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
