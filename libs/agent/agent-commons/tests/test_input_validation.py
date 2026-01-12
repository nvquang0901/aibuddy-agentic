"""Tests for input validation in request models.

Tests the BaseQueryRequest validation behavior (loose mode).
"""

import pytest
from pydantic import ValidationError

from agent_commons.http.models import BaseQueryRequest


class TestQueryValidation:
    """Tests for query field validation."""

    def test_valid_query(self):
        """Test that valid query passes."""
        request = BaseQueryRequest(query="Hello, how are you?")
        assert request.query == "Hello, how are you?"

    def test_query_strips_whitespace(self):
        """Test that query whitespace is stripped."""
        request = BaseQueryRequest(query="  Hello  ")
        assert request.query == "Hello"

    def test_empty_query_raises_error(self):
        """Test that empty query raises validation error."""
        with pytest.raises(ValidationError) as exc_info:
            BaseQueryRequest(query="")
        assert "Query cannot be empty" in str(exc_info.value)

    def test_whitespace_only_query_raises_error(self):
        """Test that whitespace-only query raises error."""
        with pytest.raises(ValidationError) as exc_info:
            BaseQueryRequest(query="   ")
        assert "Query cannot be empty" in str(exc_info.value)

    def test_long_query_truncated(self):
        """Test that long query is truncated (loose mode)."""
        long_query = "a" * 20000
        request = BaseQueryRequest(query=long_query)
        assert len(request.query) == 10000  # Truncated to MAX_QUERY_LENGTH


class TestSessionIdValidation:
    """Tests for session_id field validation."""

    def test_valid_session_id(self):
        """Test that valid session_id passes."""
        request = BaseQueryRequest(query="test", session_id="abc-123_XYZ")
        assert request.session_id == "abc-123_XYZ"

    def test_none_session_id(self):
        """Test that None session_id is allowed."""
        request = BaseQueryRequest(query="test", session_id=None)
        assert request.session_id is None

    def test_session_id_strips_whitespace(self):
        """Test that session_id whitespace is stripped."""
        request = BaseQueryRequest(query="test", session_id="  abc123  ")
        assert request.session_id == "abc123"

    def test_empty_session_id_becomes_none(self):
        """Test that empty session_id becomes None."""
        request = BaseQueryRequest(query="test", session_id="")
        assert request.session_id is None

    def test_long_session_id_truncated(self):
        """Test that long session_id is truncated."""
        long_id = "a" * 200
        request = BaseQueryRequest(query="test", session_id=long_id)
        assert len(request.session_id) == 128

    def test_invalid_format_logs_warning(self):
        """Test that invalid format still works but logs warning (loose mode)."""
        # Should not raise error - just log warning
        request = BaseQueryRequest(query="test", session_id="has spaces")
        assert request.session_id == "has spaces"


class TestGradeValidation:
    """Tests for grade field validation."""

    def test_valid_grade(self):
        """Test that valid grade passes."""
        request = BaseQueryRequest(query="test", grade=5)
        assert request.grade == 5

    def test_none_grade_defaults_to_12(self):
        """Test that None grade defaults to 12."""
        request = BaseQueryRequest(query="test", grade=None)
        assert request.grade == 12

    def test_grade_below_range_defaults(self):
        """Test that grade below 1 defaults to 12 (loose mode)."""
        request = BaseQueryRequest(query="test", grade=0)
        assert request.grade == 12

    def test_grade_above_range_defaults(self):
        """Test that grade above 12 defaults to 12 (loose mode)."""
        request = BaseQueryRequest(query="test", grade=15)
        assert request.grade == 12

    def test_grade_at_boundaries(self):
        """Test that grades at boundaries work."""
        request1 = BaseQueryRequest(query="test", grade=1)
        assert request1.grade == 1

        request12 = BaseQueryRequest(query="test", grade=12)
        assert request12.grade == 12


class TestHintsGivenValidation:
    """Tests for hints_given field validation."""

    def test_valid_hints_given(self):
        """Test that valid hints_given passes."""
        request = BaseQueryRequest(query="test", hints_given=2)
        assert request.hints_given == 2

    def test_none_hints_given_defaults_to_0(self):
        """Test that None hints_given defaults to 0."""
        request = BaseQueryRequest(query="test", hints_given=None)
        assert request.hints_given == 0

    def test_negative_hints_given_defaults_to_0(self):
        """Test that negative hints_given defaults to 0 (loose mode)."""
        request = BaseQueryRequest(query="test", hints_given=-1)
        assert request.hints_given == 0


class TestMetadataValidation:
    """Tests for metadata field validation."""

    def test_valid_metadata(self):
        """Test that valid metadata passes."""
        request = BaseQueryRequest(query="test", metadata={"key": "value"})
        assert request.metadata == {"key": "value"}

    def test_none_metadata(self):
        """Test that None metadata is allowed."""
        request = BaseQueryRequest(query="test", metadata=None)
        assert request.metadata is None

    def test_empty_metadata(self):
        """Test that empty metadata is allowed."""
        request = BaseQueryRequest(query="test", metadata={})
        assert request.metadata == {}

    def test_large_metadata_reduced(self):
        """Test that large metadata is reduced to essential keys (loose mode)."""
        # Create metadata larger than 50KB
        large_metadata = {
            "class_num": 5,
            "huge_data": "x" * 60000,
        }
        request = BaseQueryRequest(query="test", metadata=large_metadata)
        # Should keep only essential keys
        assert "class_num" in request.metadata
        assert "huge_data" not in request.metadata


class TestFullRequest:
    """Tests for complete request objects."""

    def test_minimal_request(self):
        """Test minimal valid request."""
        request = BaseQueryRequest(query="Hello")

        assert request.query == "Hello"
        assert request.session_id is None
        assert request.grade == 12
        assert request.hints_given == 0
        assert request.metadata is None

    def test_full_request(self):
        """Test full valid request."""
        request = BaseQueryRequest(
            query="What is AI?",
            session_id="sess-123",
            grade=8,
            hints_given=1,
            max_hints=3,
            metadata={"class_num": 8, "subject": "ttnt"},
            messages=[{"role": "user", "content": "Hi"}],
            user_id="user-456",
            kb_id=10,
        )

        assert request.query == "What is AI?"
        assert request.session_id == "sess-123"
        assert request.grade == 8
        assert request.hints_given == 1
        assert request.max_hints == 3
        assert request.metadata["class_num"] == 8
        assert len(request.messages) == 1
        assert request.user_id == "user-456"
        assert request.kb_id == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
