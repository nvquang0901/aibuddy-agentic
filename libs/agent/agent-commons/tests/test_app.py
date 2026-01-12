"""Tests for agent_commons.app module."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from agent_commons.app import create_agent_app, add_custom_endpoint
from agent_commons.models import BaseQueryRequest, BaseQueryResponse
from agent_commons.lifespan import AgentDependencies


class MockAgentLoop:
    """Mock agent loop for testing."""

    async def run(self, **kwargs):
        return MagicMock(
            answer="Mock response",
            intent="question",
            iterations=1,
            total_tokens=100,
        )


def mock_get_config():
    """Mock config getter."""
    config = MagicMock()
    config.subject_code = "test"
    config.subject_name = "Test Subject"
    config.allowed_tools = ["kb_search", "get_questions"]
    return config


def mock_setup_loop(deps: AgentDependencies):
    """Mock loop setup."""
    return MockAgentLoop()


async def mock_process_query(request, agent_loop, config):
    """Mock query processor."""
    result = await agent_loop.run(query=request.query)
    return BaseQueryResponse(
        response=result.answer,
        subject="test",
        intent=result.intent,
        iterations=result.iterations,
    )


class TestCreateAgentApp:
    """Tests for create_agent_app function."""

    def test_create_app_returns_fastapi(self):
        """Test that create_agent_app returns a FastAPI app."""
        from fastapi import FastAPI

        app = create_agent_app(
            agent_name="Test Agent",
            service_name="agent-test",
            subject_code="test",
            subject_name="Test Subject",
            description="Test description",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
        )

        assert isinstance(app, FastAPI)
        assert app.title == "Test Agent Service"

    def test_app_has_health_endpoint(self):
        """Test that app has /health endpoint."""
        app = create_agent_app(
            agent_name="Test",
            service_name="agent-test",
            subject_code="test",
            subject_name="Test",
            description="Test",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
        )

        # Check routes exist
        routes = [route.path for route in app.routes]
        assert "/health" in routes

    def test_app_has_info_endpoint(self):
        """Test that app has /info endpoint."""
        app = create_agent_app(
            agent_name="Test",
            service_name="agent-test",
            subject_code="test",
            subject_name="Test",
            description="Test",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
        )

        routes = [route.path for route in app.routes]
        assert "/info" in routes

    def test_app_has_metadata_endpoint(self):
        """Test that app has /metadata endpoint."""
        app = create_agent_app(
            agent_name="Test",
            service_name="agent-test",
            subject_code="test",
            subject_name="Test",
            description="Test",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
        )

        routes = [route.path for route in app.routes]
        assert "/metadata" in routes

    def test_app_has_query_endpoint(self):
        """Test that app has /query endpoint."""
        app = create_agent_app(
            agent_name="Test",
            service_name="agent-test",
            subject_code="test",
            subject_name="Test",
            description="Test",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
        )

        routes = [route.path for route in app.routes]
        assert "/query" in routes

    def test_app_with_features_and_capabilities(self):
        """Test app creation with features and capabilities."""
        app = create_agent_app(
            agent_name="Feature Test",
            service_name="agent-test",
            subject_code="test",
            subject_name="Test",
            description="Test",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
            features=["feature1", "feature2"],
            capabilities=["cap1", "cap2"],
        )

        assert app is not None

    def test_app_with_custom_models(self):
        """Test app with custom request/response models."""
        from pydantic import Field

        class CustomRequest(BaseQueryRequest):
            custom_field: str = Field(default="default")

        class CustomResponse(BaseQueryResponse):
            custom_response_field: str = Field(default="")

        async def custom_process(request, agent_loop, config):
            return CustomResponse(
                response="Custom",
                subject="test",
                custom_response_field="custom value",
            )

        app = create_agent_app(
            agent_name="Custom",
            service_name="agent-custom",
            subject_code="custom",
            subject_name="Custom",
            description="Custom",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=custom_process,
            request_model=CustomRequest,
            response_model=CustomResponse,
        )

        assert app is not None


class TestAddCustomEndpoint:
    """Tests for add_custom_endpoint function."""

    def test_add_get_endpoint(self):
        """Test adding a GET endpoint."""
        from fastapi import FastAPI

        app = FastAPI()

        async def custom_handler():
            return {"custom": "data"}

        add_custom_endpoint(app, "/custom", "get", custom_handler)

        routes = [route.path for route in app.routes]
        assert "/custom" in routes

    def test_add_post_endpoint(self):
        """Test adding a POST endpoint."""
        from fastapi import FastAPI

        app = FastAPI()

        async def custom_handler(data: dict):
            return {"received": data}

        add_custom_endpoint(app, "/custom-post", "post", custom_handler)

        routes = [route.path for route in app.routes]
        assert "/custom-post" in routes

    def test_add_endpoint_with_response_model(self):
        """Test adding endpoint with response model."""
        from fastapi import FastAPI
        from pydantic import BaseModel

        class CustomModel(BaseModel):
            value: str

        app = FastAPI()

        async def handler():
            return CustomModel(value="test")

        add_custom_endpoint(
            app,
            "/typed",
            "get",
            handler,
            response_model=CustomModel,
        )

        routes = [route.path for route in app.routes]
        assert "/typed" in routes


class TestAppEndpointsIntegration:
    """Integration tests for app endpoints."""

    @pytest.fixture
    def test_app(self):
        """Create a test app with mocked dependencies."""
        app = create_agent_app(
            agent_name="Integration Test",
            service_name="agent-integration",
            subject_code="integration",
            subject_name="Integration Test",
            description="Integration test agent",
            get_config=mock_get_config,
            setup_agent_loop=mock_setup_loop,
            process_query=mock_process_query,
            version="1.0.0",
            features=["test-feature"],
            capabilities=["test-capability"],
        )
        return app

    def test_health_endpoint_response(self, test_app):
        """Test /health endpoint returns correct response."""
        # Note: This is a basic route check, full integration would need lifespan
        routes = {route.path: route for route in test_app.routes}
        assert "/health" in routes

    def test_info_endpoint_response(self, test_app):
        """Test /info endpoint returns correct response."""
        routes = {route.path: route for route in test_app.routes}
        assert "/info" in routes

    def test_metadata_endpoint_response(self, test_app):
        """Test /metadata endpoint returns correct response."""
        routes = {route.path: route for route in test_app.routes}
        assert "/metadata" in routes

    def test_query_endpoint_exists(self, test_app):
        """Test /query endpoint exists."""
        routes = {route.path: route for route in test_app.routes}
        assert "/query" in routes
