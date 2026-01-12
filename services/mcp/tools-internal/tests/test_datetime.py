"""Unit tests for tools-internal datetime functionality."""
import pytest
from datetime import datetime

import sys
sys.path.insert(0, "d:/Gitlab/AI Buddy Agentic/ai-buddy-agentic/services/mcp/tools-internal/src")


class TestDateParsing:
    """Tests for date parsing with validation."""

    def test_parse_iso_format(self):
        """Test parsing ISO date format."""
        from mcp_tools_internal.server import parse_datetime
        
        result = parse_datetime("2024-01-15")
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15

    def test_parse_datetime_format(self):
        """Test parsing datetime format."""
        from mcp_tools_internal.server import parse_datetime
        
        result = parse_datetime("2024-01-15 10:30:00")
        assert result.hour == 10
        assert result.minute == 30
        assert result.second == 0

    def test_parse_european_format(self):
        """Test parsing dd/mm/yyyy format."""
        from mcp_tools_internal.server import parse_datetime
        
        result = parse_datetime("15/01/2024")
        assert result.day == 15
        assert result.month == 1
        assert result.year == 2024

    def test_reject_too_long_input(self):
        """Test that overly long input is rejected."""
        from mcp_tools_internal.server import parse_datetime, get_config
        
        config = get_config()
        long_input = "a" * (config.max_date_input_length + 1)
        
        with pytest.raises(ValueError) as exc_info:
            parse_datetime(long_input)
        
        assert "too long" in str(exc_info.value)

    def test_reject_invalid_format(self):
        """Test that invalid format raises ValueError."""
        from mcp_tools_internal.server import parse_datetime
        
        with pytest.raises(ValueError):
            parse_datetime("not-a-date")


class TestTimezoneHandling:
    """Tests for timezone handling."""

    def test_default_timezone(self):
        """Test that default timezone is used when not specified."""
        from mcp_tools_internal.server import get_timezone, get_config
        
        config = get_config()
        tz = get_timezone()
        
        assert str(tz) == config.default_timezone

    def test_custom_timezone(self):
        """Test using a custom timezone."""
        from mcp_tools_internal.server import get_timezone
        
        tz = get_timezone("UTC")
        assert str(tz) == "UTC"

    def test_invalid_timezone_fallback(self):
        """Test that invalid timezone falls back to UTC."""
        from mcp_tools_internal.server import get_timezone
        
        tz = get_timezone("Invalid/Timezone")
        assert str(tz) == "UTC"


class TestConfig:
    """Tests for tools internal config."""

    def test_config_singleton(self):
        """Test that config is a singleton."""
        from mcp_tools_internal.server import get_config
        
        config1 = get_config()
        config2 = get_config()
        
        assert config1 is config2

    def test_config_defaults(self):
        """Test config default values."""
        from mcp_tools_internal.tools.config import ToolsConfig
        
        config = ToolsConfig()
        
        assert config.default_timezone == "Asia/Ho_Chi_Minh"
        assert config.max_date_input_length == 100
        assert config.allowed_hosts == "*"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
