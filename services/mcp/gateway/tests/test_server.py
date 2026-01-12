"""Unit tests for MCP Gateway server."""
import pytest
from unittest.mock import MagicMock, AsyncMock
from typing import Dict, Any

# Import test target
import sys
sys.path.insert(0, "d:/Gitlab/AI Buddy Agentic/ai-buddy-agentic/services/mcp/gateway/src")


class TestAggregatorFactory:
    """Tests for AggregatorFactory pattern."""

    def test_get_aggregator_singleton(self):
        """Test that get_aggregator returns singleton."""
        from mcp_gateway.server import AggregatorFactory, ToolAggregator
        
        AggregatorFactory.reset()
        agg1 = AggregatorFactory.get_aggregator()
        agg2 = AggregatorFactory.get_aggregator()
        
        assert agg1 is agg2
        assert isinstance(agg1, ToolAggregator)

    def test_set_aggregator_for_testing(self):
        """Test that set_aggregator allows DI for tests."""
        from mcp_gateway.server import AggregatorFactory, ToolAggregator
        
        mock_agg = MagicMock(spec=ToolAggregator)
        AggregatorFactory.set_aggregator(mock_agg)
        
        result = AggregatorFactory.get_aggregator()
        assert result is mock_agg
        
        # Reset for other tests
        AggregatorFactory.reset()

    def test_get_aggregator_with_injection(self):
        """Test DI via get_aggregator parameter."""
        from mcp_gateway.server import AggregatorFactory, ToolAggregator
        
        mock_agg = MagicMock(spec=ToolAggregator)
        result = AggregatorFactory.get_aggregator(mock_agg)
        
        assert result is mock_agg


class TestCreateArgModelFromSchema:
    """Tests for JSON schema to Pydantic model conversion."""

    def test_simple_types(self):
        """Test conversion of simple JSON schema types."""
        from mcp_gateway.server import create_arg_model_from_schema
        
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "User name"},
                "age": {"type": "integer", "description": "User age"},
                "active": {"type": "boolean"},
            },
            "required": ["name"]
        }
        
        model = create_arg_model_from_schema("test_tool", schema)
        assert model is not None
        
        # Test instantiation
        instance = model(name="test", age=25, active=True)
        assert instance.name == "test"
        assert instance.age == 25
        assert instance.active == True

    def test_nested_object(self):
        """Test conversion of nested object schema."""
        from mcp_gateway.server import create_arg_model_from_schema
        
        schema = {
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "email": {"type": "string"}
                    },
                    "required": ["name"]
                }
            }
        }
        
        model = create_arg_model_from_schema("nested_tool", schema)
        assert model is not None

    def test_array_with_items(self):
        """Test conversion of array schema with items."""
        from mcp_gateway.server import create_arg_model_from_schema
        
        schema = {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            }
        }
        
        model = create_arg_model_from_schema("array_tool", schema)
        assert model is not None

    def test_optional_fields(self):
        """Test handling of optional fields."""
        from mcp_gateway.server import create_arg_model_from_schema
        
        schema = {
            "type": "object",
            "properties": {
                "required_field": {"type": "string"},
                "optional_field": {"type": "string", "default": "default_value"}
            },
            "required": ["required_field"]
        }
        
        model = create_arg_model_from_schema("optional_tool", schema)
        instance = model(required_field="test")
        
        assert instance.required_field == "test"
        assert instance.optional_field == "default_value"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
