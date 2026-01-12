"""
FastAPI application factory for AI Buddy subject agents.

Provides a factory function to create complete FastAPI applications
with all standard endpoints, reducing boilerplate in individual agents.
"""

from typing import Any, Callable, List, Optional, Type

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from agent_commons.http.models import (
    BaseQueryRequest,
    BaseQueryResponse,
    HealthResponse,
    MetadataResponse,
    InfoResponse,
)
from agent_commons.http.lifespan import (
    create_agent_lifespan,
    get_dependencies,
    AgentDependencies,
)
from agent_commons.http.middleware import setup_health_check_filter, RequestIdMiddleware


def get_user_friendly_error(error: Exception) -> str:
    """Convert technical error to user-friendly message.

    Args:
        error: The original exception

    Returns:
        User-friendly error message in Vietnamese
    """
    error_str = str(error).lower()

    # OpenAI/LLM API errors
    if "error code: 400" in error_str or "invalid parameter" in error_str:
        return "Xin lỗi, có lỗi xảy ra khi xử lý yêu cầu. Vui lòng thử lại."

    if "error code: 401" in error_str or "unauthorized" in error_str or "invalid api key" in error_str:
        return "Xin lỗi, hệ thống đang gặp sự cố kết nối. Vui lòng thử lại sau."

    if "error code: 429" in error_str or "rate limit" in error_str:
        return "Hệ thống đang quá tải. Vui lòng đợi một chút và thử lại."

    if "error code: 500" in error_str or "error code: 502" in error_str or "error code: 503" in error_str:
        return "Hệ thống đang bảo trì. Vui lòng thử lại sau."

    if "timeout" in error_str or "timed out" in error_str:
        return "Yêu cầu mất quá nhiều thời gian. Vui lòng thử lại."

    if "connection" in error_str and ("refused" in error_str or "error" in error_str):
        return "Không thể kết nối đến hệ thống. Vui lòng thử lại sau."

    if "messages with role 'tool'" in error_str:
        return "Xin lỗi, có lỗi xảy ra khi xử lý hội thoại. Vui lòng bắt đầu cuộc trò chuyện mới."

    # Generic error
    return "Xin lỗi, có lỗi xảy ra. Vui lòng thử lại sau."


def create_agent_app(
    # Required parameters
    agent_name: str,
    service_name: str,
    subject_code: str,
    subject_name: str,
    description: str,
    get_config: Callable[[], Any],
    setup_agent_loop: Callable[[AgentDependencies], Any],
    # Query handling
    process_query: Callable[[Any, Any, Any], Any],
    request_model: Type[BaseModel] = BaseQueryRequest,
    response_model: Type[BaseModel] = BaseQueryResponse,
    # Metadata
    version: str = "0.1.0",
    features: Optional[List[str]] = None,
    capabilities: Optional[List[str]] = None,
    # Hooks
    on_startup: Optional[Callable[[AgentDependencies], None]] = None,
    on_shutdown: Optional[Callable[[AgentDependencies], None]] = None,
) -> FastAPI:
    """Create a complete FastAPI application for an agent.

    This factory creates a standardized FastAPI app with:
    - /health endpoint for health checks
    - /info endpoint for agent information
    - /metadata endpoint for orchestrator routing
    - /query POST endpoint for processing queries

    Args:
        agent_name: Display name (e.g., "SD Agent")
        service_name: Service identifier (e.g., "agent-sd")
        subject_code: Subject code (e.g., "sd")
        subject_name: Human-readable name (e.g., "Sống Đẹp")
        description: Agent description for metadata
        get_config: Function to get agent configuration
        setup_agent_loop: Function to create agent loop from dependencies
        process_query: Async function (request, agent_loop, config) -> response
        request_model: Pydantic model for query request
        response_model: Pydantic model for query response
        version: Service version
        features: List of agent features for /info
        capabilities: List of capabilities for /metadata
        on_startup: Optional startup hook
        on_shutdown: Optional shutdown hook

    Returns:
        Configured FastAPI application

    Example:
        async def process_sd_query(request, agent_loop, config):
            result = await agent_loop.run(
                session_id=request.session_id,
                query=request.query,
                grade=request.grade,
            )
            return SDQueryResponse(
                response=result.answer,
                subject="sd",
            )

        app = create_agent_app(
            agent_name="SD Agent",
            service_name="agent-sd",
            subject_code="sd",
            subject_name="Sống Đẹp",
            description="Life Skills Agent",
            get_config=get_config,
            setup_agent_loop=setup_sd_loop,
            process_query=process_sd_query,
            request_model=SDQueryRequest,
            response_model=SDQueryResponse,
        )
    """
    # Setup health check log filter
    setup_health_check_filter()

    # Create lifespan
    lifespan = create_agent_lifespan(
        agent_name=agent_name,
        get_config=get_config,
        setup_agent_loop=setup_agent_loop,
        on_startup=on_startup,
        on_shutdown=on_shutdown,
    )

    # Create FastAPI app
    app = FastAPI(
        title=f"{agent_name} Service",
        description=description,
        version=version,
        lifespan=lifespan,
    )

    # Add request ID middleware for tracing
    app.add_middleware(RequestIdMiddleware)

    # Health check endpoint
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        return HealthResponse(
            status="healthy",
            service=service_name,
            version=version,
        )

    # Info endpoint
    @app.get("/info", response_model=InfoResponse)
    async def get_info():
        """Get agent information."""
        return InfoResponse(
            service=service_name,
            subject=subject_code,
            subject_name=subject_name,
            version=version,
            features=features or [],
        )

    # Metadata endpoint (for orchestrator)
    @app.get("/metadata", response_model=MetadataResponse)
    async def get_metadata():
        """Get agent metadata for Orchestrator routing."""
        config = get_config()
        tools = getattr(config, "allowed_tools", [])
        return MetadataResponse(
            name=agent_name,
            version=version,
            description=description,
            capabilities=capabilities or [],
            tools=tools,
        )

    # Query endpoint
    @app.post("/query", response_model=response_model)
    async def query(request: request_model, fastapi_request: Request):
        """Process a query through the agent."""
        import logging
        logger = logging.getLogger(__name__)

        try:
            deps = get_dependencies(fastapi_request.app)
            agent_loop = deps.agent_loop
            config = deps.config

            if agent_loop is None:
                logger.warning("Agent loop not initialized, returning error response")
                raise HTTPException(
                    status_code=503,
                    detail="Agent chưa được khởi tạo. Vui lòng thử lại sau."
                )

            # Call the agent-specific query processor
            response = await process_query(request, agent_loop, config)
            return response

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Query error: {e}", exc_info=True)
            # Return user-friendly error message instead of technical details
            user_message = get_user_friendly_error(e)
            raise HTTPException(status_code=500, detail=user_message)

    return app


def add_custom_endpoint(
    app: FastAPI,
    path: str,
    method: str,
    handler: Callable,
    response_model: Optional[Type[BaseModel]] = None,
    **kwargs,
) -> None:
    """Add a custom endpoint to an agent app.

    Args:
        app: FastAPI application
        path: Endpoint path (e.g., "/analyze")
        method: HTTP method (get, post, put, delete)
        handler: Async handler function
        response_model: Optional response model
        **kwargs: Additional FastAPI route options
    """
    route_method = getattr(app, method.lower())
    if response_model:
        route_method(path, response_model=response_model, **kwargs)(handler)
    else:
        route_method(path, **kwargs)(handler)
