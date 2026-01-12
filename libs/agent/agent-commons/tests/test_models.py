"""Tests for agent_commons.models module."""

import pytest
from pydantic import ValidationError

from agent_commons.models import (
    BaseQueryRequest,
    BaseQueryResponse,
    HealthResponse,
    MetadataResponse,
    InfoResponse,
    ErrorResponse,
)


class TestBaseQueryRequest:
    """Tests for BaseQueryRequest model."""

    def test_minimal_request(self):
        """Test creating request with only required fields."""
        request = BaseQueryRequest(query="Hello")
        assert request.query == "Hello"
        assert request.session_id is None
        assert request.user_id is None
        assert request.grade == 12  # default
        assert request.hints_given == 0  # default

    def test_full_request(self, sample_query_request):
        """Test creating request with all fields."""
        request = BaseQueryRequest(**sample_query_request)
        assert request.query == "What is the meaning of life?"
        assert request.session_id == "test-session-123"
        assert request.user_id == "user-456"
        assert request.grade == 10
        assert request.kb_id == 40

    def test_missing_required_field(self):
        """Test that missing query raises validation error."""
        with pytest.raises(ValidationError):
            BaseQueryRequest()

    def test_with_messages(self):
        """Test request with conversation history."""
        request = BaseQueryRequest(
            query="Follow up question",
            messages=[
                {"role": "user", "content": "First message"},
                {"role": "assistant", "content": "Response"},
            ],
        )
        assert len(request.messages) == 2
        assert request.messages[0]["role"] == "user"

    def test_with_metadata(self):
        """Test request with metadata."""
        request = BaseQueryRequest(
            query="Hello",
            metadata={"custom_field": "value", "class_num": 8},
        )
        assert request.metadata["custom_field"] == "value"
        assert request.metadata["class_num"] == 8


class TestBaseQueryResponse:
    """Tests for BaseQueryResponse model."""

    def test_minimal_response(self):
        """Test creating response with only required fields."""
        response = BaseQueryResponse(
            response="Hello back!",
            subject="test",
        )
        assert response.response == "Hello back!"
        assert response.subject == "test"
        assert response.intent is None

    def test_full_response(self):
        """Test creating response with all fields."""
        response = BaseQueryResponse(
            response="Answer text",
            subject="sd",
            intent="question",
            confidence=0.95,
            hints_given=2,
            iterations=3,
            metadata={"tokens": 100},
        )
        assert response.response == "Answer text"
        assert response.confidence == 0.95
        assert response.iterations == 3

    def test_missing_required_fields(self):
        """Test that missing required fields raise validation error."""
        with pytest.raises(ValidationError):
            BaseQueryResponse(response="Only response")


class TestHealthResponse:
    """Tests for HealthResponse model."""

    def test_health_response(self):
        """Test creating health response."""
        response = HealthResponse(
            status="healthy",
            service="agent-test",
            version="0.1.0",
        )
        assert response.status == "healthy"
        assert response.service == "agent-test"

    def test_default_values(self):
        """Test default values."""
        response = HealthResponse(service="agent-test")
        assert response.status == "healthy"
        assert response.version == "0.1.0"


class TestMetadataResponse:
    """Tests for MetadataResponse model."""

    def test_metadata_response(self):
        """Test creating metadata response."""
        response = MetadataResponse(
            name="Test Agent",
            description="Test description",
            capabilities=["teaching", "testing"],
            tools=["kb_search", "get_questions"],
        )
        assert response.name == "Test Agent"
        assert len(response.capabilities) == 2
        assert "kb_search" in response.tools

    def test_default_lists(self):
        """Test default empty lists."""
        response = MetadataResponse(
            name="Test",
            description="Test",
        )
        assert response.capabilities == []
        assert response.tools == []


class TestInfoResponse:
    """Tests for InfoResponse model."""

    def test_info_response(self):
        """Test creating info response."""
        response = InfoResponse(
            service="agent-test",
            subject="test",
            subject_name="Test Subject",
            features=["feature1", "feature2"],
        )
        assert response.service == "agent-test"
        assert len(response.features) == 2


class TestErrorResponse:
    """Tests for ErrorResponse model."""

    def test_error_response(self):
        """Test creating error response."""
        response = ErrorResponse(
            error="Something went wrong",
            detail="Detailed error message",
            code="ERR_001",
        )
        assert response.error == "Something went wrong"
        assert response.detail == "Detailed error message"
        assert response.code == "ERR_001"

    def test_minimal_error(self):
        """Test error with only required field."""
        response = ErrorResponse(error="Error")
        assert response.error == "Error"
        assert response.detail is None
        assert response.code is None
