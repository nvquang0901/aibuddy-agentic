"""
Global pytest fixtures for AI Buddy Agentic tests.

Provides fixtures for test isolation by resetting global state between tests.
Supports parallel test execution with pytest-xdist.

Usage:
    @pytest.mark.asyncio
    async def test_something(reset_global_state):
        # Test runs with clean global state
        pass

    @pytest.mark.asyncio
    async def test_with_mocks(mock_http_client, mock_redis_client):
        # Test with mocked clients
        pass
"""
import asyncio
from typing import AsyncGenerator, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio


# =============================================================================
# Reset Functions
# =============================================================================

async def reset_app_state():
    """Reset all app module global state."""
    from app.main import reset_app_config, reset_services
    from app.config import reset_endpoints_config, reset_redis_config, reset_performance_config
    from app.http.client_manager import HTTPClientManager
    from app.redis.pool_manager import RedisPoolManager
    from app.websocket.manager import reset_connection_manager
    from app.services.session_service import reset_session_service
    from app.services.vision_service import reset_vision_service
    from app.services.progress_service import reset_progress_service
    from app.analytics.service import reset_analytics_service
    from app.admin.kb_manager import reset_kb_manager

    reset_app_config()
    reset_endpoints_config()
    reset_redis_config()
    reset_performance_config()
    await HTTPClientManager.reset()
    await RedisPoolManager.reset()
    await reset_connection_manager()
    await reset_session_service()
    await reset_vision_service()
    await reset_progress_service()
    await reset_services()
    await reset_analytics_service()
    await reset_kb_manager()


async def reset_core_state():
    """Reset all core library global state."""
    try:
        from core.di import container, GlobalStateRegistry
        await container.reset()
    except ImportError:
        pass

    try:
        from llm_core.config import reset_llm_config
        reset_llm_config()
    except ImportError:
        pass

    try:
        from database.connection import reset_database
        await reset_database()
    except ImportError:
        pass

    try:
        from core.telemetry.metrics import reset_metrics
        reset_metrics()
    except ImportError:
        pass

    try:
        from core.conversation_history import reset_history_store
        reset_history_store()
    except ImportError:
        pass

    try:
        from agent_communication.bus import reset_message_bus
        await reset_message_bus()
    except ImportError:
        pass

    try:
        from agent_communication.card import reset_card_manager
        reset_card_manager()
    except ImportError:
        pass

    try:
        from agent_communication.discovery import reset_discovery_service
        await reset_discovery_service()
    except ImportError:
        pass

    try:
        from core.telemetry.otel_tracer import reset_otel_tracer
        reset_otel_tracer()
    except ImportError:
        pass

    try:
        from core.history_middleware import reset_history_middleware
        reset_history_middleware()
    except ImportError:
        pass

    try:
        from agent_commons.memory.stores.redis_store import reset_redis_chat_store
        await reset_redis_chat_store()
    except ImportError:
        pass

    try:
        from agent_behavior_config.config import reset_config as reset_behavior_config
        reset_behavior_config()
    except ImportError:
        pass


async def reset_orchestrator_state():
    """Reset orchestrator service global state."""
    try:
        from orchestrator.api import reset_orchestrator
        from orchestrator.config import reset_agent_endpoints
        await reset_orchestrator()
        reset_agent_endpoints()
    except ImportError:
        pass


async def reset_mcp_state():
    """Reset MCP tools global state."""
    try:
        from mcp_gateway.server import reset_gateway
        await reset_gateway()
    except ImportError:
        pass

    try:
        from search_kb.config import reset_config
        from search_kb.semantic_cache import reset_search_cache
        from search_kb.embeddings import reset_embedding_service
        from search_kb.service import reset_search_kb_service
        from search_kb.circuit_breaker import reset_qdrant_circuit_breaker
        from search_kb.reranker import reset_reranker
        from search_kb.query_expansion import reset_query_expansion
        reset_config()
        await reset_search_cache()
        await reset_embedding_service()
        await reset_search_kb_service()
        reset_qdrant_circuit_breaker()
        reset_reranker()
        reset_query_expansion()
    except ImportError:
        pass

    try:
        from quiz.config import reset_quiz_config
        reset_quiz_config()
    except ImportError:
        pass

    try:
        from vision.config import reset_config as reset_vision_config
        reset_vision_config()
    except ImportError:
        pass

    try:
        from music.config import reset_config as reset_music_config
        reset_music_config()
    except ImportError:
        pass

    try:
        from lms.config import reset_lms_config
        from lms.service import reset_lms_service
        reset_lms_config()
        await reset_lms_service()
    except ImportError:
        pass

    try:
        from pdf.config import reset_all_configs as reset_pdf_configs
        reset_pdf_configs()
    except ImportError:
        pass

    try:
        from tts.cache import reset_response_cache
        await reset_response_cache()
    except ImportError:
        pass


async def reset_feature_state():
    """Reset all feature library global state."""
    # Guardrails
    try:
        from guardrails.pipeline import reset_guardrails_pipeline
        from guardrails.toxicity import reset_toxicity_filter
        from guardrails.pii import reset_pii_detector
        from guardrails.rate_limiter import reset_rate_limiter
        from guardrails.schema import reset_output_validator
        from guardrails.moderation import reset_content_moderator
        await reset_guardrails_pipeline()
        reset_toxicity_filter()
        reset_pii_detector()
        reset_rate_limiter()
        reset_output_validator()
        reset_content_moderator()
    except ImportError:
        pass

    # Evaluation
    try:
        from evaluation.pipeline import reset_evaluation_pipeline
        from evaluation.benchmark import reset_default_registry as reset_benchmark_registry, reset_default_runner
        from evaluation.ab_testing import reset_default_manager as reset_ab_manager
        from evaluation.comparator import reset_default_comparator, reset_default_registry as reset_comparator_registry
        from evaluation.hallucination import reset_default_detector
        from evaluation.quality import reset_default_evaluator
        await reset_evaluation_pipeline()
        reset_benchmark_registry()
        reset_default_runner()
        reset_ab_manager()
        reset_default_comparator()
        reset_comparator_registry()
        reset_default_detector()
        reset_default_evaluator()
    except ImportError:
        pass

    # Resource Optimization
    try:
        from resource_optimization.cost_optimizer import reset_cost_optimizer
        from resource_optimization.cache import reset_cache
        from resource_optimization.batch_optimizer import reset_batch_collector
        from resource_optimization.auto_scaler import reset_auto_scaler
        from resource_optimization.metrics import reset_metrics_aggregator
        from resource_optimization.monitor import reset_resource_monitor
        from resource_optimization.load_balancer import reset_load_balancer
        await reset_cost_optimizer()
        await reset_cache()
        reset_batch_collector()
        await reset_auto_scaler()
        reset_metrics_aggregator()
        await reset_resource_monitor()
        reset_load_balancer()
    except ImportError:
        pass

    # Resilience
    try:
        from resilience.health import reset_default_monitor
        await reset_default_monitor()
    except ImportError:
        pass

    # Human Loop
    try:
        from human_loop.handlers import reset_default_handler
        reset_default_handler()
    except ImportError:
        pass

    # Preprocessing
    try:
        from preprocessing.normalizer import reset_normalizer
        reset_normalizer()
    except ImportError:
        pass


# =============================================================================
# Core Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for session scope."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def reset_global_state():
    """
    Reset all global state before and after each test.

    This fixture ensures test isolation by resetting all singletons
    and global variables to their initial state.

    Usage:
        @pytest.mark.asyncio
        async def test_something(reset_global_state):
            # Global state is clean
            pass
    """
    # Setup: Reset before test
    await reset_app_state()
    await reset_core_state()
    await reset_orchestrator_state()
    await reset_mcp_state()
    await reset_feature_state()

    yield

    # Teardown: Reset after test
    await reset_app_state()
    await reset_core_state()
    await reset_orchestrator_state()
    await reset_mcp_state()
    await reset_feature_state()


# =============================================================================
# Mock Fixtures
# =============================================================================

@pytest_asyncio.fixture
async def mock_http_client():
    """
    Provide a mock HTTP client for tests.

    Returns an AsyncMock configured to simulate httpx.AsyncClient behavior.
    """
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=MagicMock(
        status_code=200,
        json=MagicMock(return_value={}),
        text="",
        content=b"",
    ))
    mock_client.post = AsyncMock(return_value=MagicMock(
        status_code=200,
        json=MagicMock(return_value={}),
        text="",
        content=b"",
    ))
    mock_client.aclose = AsyncMock()

    yield mock_client

    await mock_client.aclose()


@pytest_asyncio.fixture
async def mock_redis_client():
    """
    Provide a mock Redis client for tests.

    Returns an AsyncMock configured to simulate redis.asyncio.Redis behavior.
    """
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=None)
    mock_client.set = AsyncMock(return_value=True)
    mock_client.delete = AsyncMock(return_value=1)
    mock_client.exists = AsyncMock(return_value=0)
    mock_client.expire = AsyncMock(return_value=True)
    mock_client.ping = AsyncMock(return_value=True)
    mock_client.aclose = AsyncMock()

    yield mock_client

    await mock_client.aclose()


@pytest_asyncio.fixture
async def mock_database():
    """
    Provide a mock database for tests.

    Returns an AsyncMock configured to simulate AsyncIOMotorDatabase behavior.
    """
    mock_db = AsyncMock()
    mock_collection = AsyncMock()

    mock_collection.find_one = AsyncMock(return_value=None)
    mock_collection.find = MagicMock(return_value=AsyncMock())
    mock_collection.insert_one = AsyncMock(return_value=MagicMock(inserted_id="test_id"))
    mock_collection.update_one = AsyncMock(return_value=MagicMock(modified_count=1))
    mock_collection.delete_one = AsyncMock(return_value=MagicMock(deleted_count=1))

    mock_db.__getitem__ = MagicMock(return_value=mock_collection)

    yield mock_db


# =============================================================================
# Utility Fixtures
# =============================================================================

@pytest.fixture
def sample_config():
    """Provide sample configuration for tests."""
    return {
        "host": "localhost",
        "port": 8000,
        "debug": True,
        "redis_url": "redis://localhost:6379",
        "mongodb_uri": "mongodb://localhost:27017",
    }


@pytest_asyncio.fixture
async def isolated_di_container():
    """
    Provide an isolated DI container for tests.

    Creates a fresh container that doesn't share state with other tests.
    """
    try:
        from core.di import DIContainer
        container = DIContainer()
        yield container
        await container.reset()
    except ImportError:
        yield None
