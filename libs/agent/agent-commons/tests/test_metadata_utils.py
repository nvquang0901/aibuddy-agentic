"""Tests for metadata utility functions.

Tests the safe_get family of functions for metadata access.
"""

import pytest

from agent_commons.utils.metadata import (
    safe_get,
    safe_get_int,
    safe_get_str,
    safe_get_bool,
    safe_get_list,
    safe_get_dict,
    extract_grade,
    merge_metadata,
)


class TestSafeGet:
    """Tests for safe_get function."""

    def test_returns_value_when_present(self):
        """Test that value is returned when key exists."""
        metadata = {"key": "value"}
        result = safe_get(metadata, "key", "default")
        assert result == "value"

    def test_returns_default_when_key_missing(self):
        """Test that default is returned when key doesn't exist."""
        metadata = {"other": "value"}
        result = safe_get(metadata, "key", "default")
        assert result == "default"

    def test_returns_default_when_metadata_none(self):
        """Test that default is returned when metadata is None."""
        result = safe_get(None, "key", "default")
        assert result == "default"

    def test_returns_default_when_value_none(self):
        """Test that default is returned when value is None."""
        metadata = {"key": None}
        result = safe_get(metadata, "key", "default")
        assert result == "default"

    def test_type_checking_passes(self):
        """Test that type checking passes for correct type."""
        metadata = {"key": 42}
        result = safe_get(metadata, "key", 0, int)
        assert result == 42

    def test_type_checking_fails_returns_default(self):
        """Test that type checking failure returns default."""
        metadata = {"key": "not_an_int"}
        result = safe_get(metadata, "key", 0, int)
        assert result == 0


class TestSafeGetInt:
    """Tests for safe_get_int function."""

    def test_returns_int_value(self):
        """Test that integer value is returned."""
        metadata = {"count": 42}
        result = safe_get_int(metadata, "count", 0)
        assert result == 42

    def test_returns_default_for_non_int(self):
        """Test that default is returned for non-integer."""
        metadata = {"count": "not_int"}
        result = safe_get_int(metadata, "count", 0)
        assert result == 0

    def test_validates_min_value(self):
        """Test that min_value validation works."""
        metadata = {"value": -5}
        result = safe_get_int(metadata, "value", 0, min_value=0)
        assert result == 0  # Returns default because -5 < 0

    def test_validates_max_value(self):
        """Test that max_value validation works."""
        metadata = {"value": 100}
        result = safe_get_int(metadata, "value", 12, max_value=12)
        assert result == 12  # Returns default because 100 > 12

    def test_passes_within_range(self):
        """Test that value within range is returned."""
        metadata = {"grade": 5}
        result = safe_get_int(metadata, "grade", 12, min_value=1, max_value=12)
        assert result == 5


class TestSafeGetStr:
    """Tests for safe_get_str function."""

    def test_returns_str_value(self):
        """Test that string value is returned."""
        metadata = {"name": "test"}
        result = safe_get_str(metadata, "name", "")
        assert result == "test"

    def test_validates_max_length(self):
        """Test that max_length validation works."""
        metadata = {"name": "this_is_a_very_long_string"}
        result = safe_get_str(metadata, "name", "", max_length=5)
        assert result == ""  # Returns default because too long

    def test_validates_allowed_values(self):
        """Test that allowed_values validation works."""
        metadata = {"status": "invalid"}
        result = safe_get_str(metadata, "status", "active", allowed_values=["active", "inactive"])
        assert result == "active"  # Returns default because not in allowed

    def test_passes_allowed_value(self):
        """Test that allowed value is returned."""
        metadata = {"status": "inactive"}
        result = safe_get_str(metadata, "status", "active", allowed_values=["active", "inactive"])
        assert result == "inactive"


class TestSafeGetBool:
    """Tests for safe_get_bool function."""

    def test_returns_bool_true(self):
        """Test that True boolean is returned."""
        metadata = {"enabled": True}
        result = safe_get_bool(metadata, "enabled", False)
        assert result is True

    def test_returns_bool_false(self):
        """Test that False boolean is returned."""
        metadata = {"enabled": False}
        result = safe_get_bool(metadata, "enabled", True)
        assert result is False

    def test_string_true_values(self):
        """Test that truthy string values work."""
        for value in ["true", "TRUE", "True", "yes", "YES", "1"]:
            metadata = {"enabled": value}
            result = safe_get_bool(metadata, "enabled", False)
            assert result is True, f"Failed for value: {value}"

    def test_string_false_values(self):
        """Test that falsy string values work."""
        for value in ["false", "FALSE", "False", "no", "NO", "0"]:
            metadata = {"enabled": value}
            result = safe_get_bool(metadata, "enabled", True)
            assert result is False, f"Failed for value: {value}"

    def test_int_as_bool(self):
        """Test that integers work as booleans."""
        assert safe_get_bool({"val": 1}, "val", False) is True
        assert safe_get_bool({"val": 0}, "val", True) is False


class TestSafeGetList:
    """Tests for safe_get_list function."""

    def test_returns_list_value(self):
        """Test that list value is returned."""
        metadata = {"items": [1, 2, 3]}
        result = safe_get_list(metadata, "items", [])
        assert result == [1, 2, 3]

    def test_returns_default_for_non_list(self):
        """Test that default is returned for non-list."""
        metadata = {"items": "not_a_list"}
        result = safe_get_list(metadata, "items", [])
        assert result == []

    def test_filters_by_item_type(self):
        """Test that items are filtered by type."""
        metadata = {"items": ["a", "b", 1, 2]}
        result = safe_get_list(metadata, "items", [], item_type=str)
        assert result == ["a", "b"]


class TestSafeGetDict:
    """Tests for safe_get_dict function."""

    def test_returns_dict_value(self):
        """Test that dict value is returned."""
        metadata = {"config": {"a": 1}}
        result = safe_get_dict(metadata, "config", {})
        assert result == {"a": 1}

    def test_returns_default_for_non_dict(self):
        """Test that default is returned for non-dict."""
        metadata = {"config": "not_a_dict"}
        result = safe_get_dict(metadata, "config", {})
        assert result == {}


class TestExtractGrade:
    """Tests for extract_grade function."""

    def test_extracts_from_class_num(self):
        """Test extraction from class_num key."""
        metadata = {"class_num": 5}
        result = extract_grade(metadata, None, 12)
        assert result == 5

    def test_extracts_from_grade(self):
        """Test extraction from grade key."""
        metadata = {"grade": 7}
        result = extract_grade(metadata, None, 12)
        assert result == 7

    def test_uses_fallback_grade(self):
        """Test that fallback_grade is used when metadata has no grade."""
        metadata = {}
        result = extract_grade(metadata, 8, 12)
        assert result == 8

    def test_uses_default_when_no_grade(self):
        """Test that default is used when no grade found."""
        metadata = {}
        result = extract_grade(metadata, None, 12)
        assert result == 12

    def test_validates_range(self):
        """Test that grade is validated within 1-12."""
        metadata = {"grade": 15}
        result = extract_grade(metadata, None, 12)
        assert result == 12  # Returns default because 15 > 12


class TestMergeMetadata:
    """Tests for merge_metadata function."""

    def test_merges_dicts(self):
        """Test that dicts are merged correctly."""
        result = merge_metadata({"a": 1}, {"b": 2})
        assert result == {"a": 1, "b": 2}

    def test_later_overrides_earlier(self):
        """Test that later dicts override earlier ones."""
        result = merge_metadata({"a": 1}, {"a": 2})
        assert result == {"a": 2}

    def test_handles_none(self):
        """Test that None dicts are handled."""
        result = merge_metadata({"a": 1}, None, {"b": 2})
        assert result == {"a": 1, "b": 2}

    def test_empty_input(self):
        """Test with no input."""
        result = merge_metadata()
        assert result == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
