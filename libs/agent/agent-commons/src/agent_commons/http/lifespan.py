"""
Application lifespan management for AI Buddy subject agents.

Provides factory functions to create FastAPI lifespan context managers
with consistent initialization and cleanup patterns.
"""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, List

from fastapi import FastAPI

logger = logging.getLogger(__name__)


@dataclass
class AgentDependencies:
    """Container for agent dependencies initialized during lifespan.

    Attributes:
        llm_core: LLM core instance for chat completions
        mcp_manager: MCP client manager for tool calls
        memory_manager: Memory manager for conversation state
        embedding_client: Embedding client for semantic search
        preprocessor: Preprocessor for intent detection and KB search
        knowledge_graph: Knowledge graph for entity relations
        config: Agent configuration
        agent_loop: Configured agent loop instance
        adaptation_client: Client for Learning & Adaptation Service
    """

    llm_core: Any = None
    mcp_manager: Any = None
    memory_manager: Any = None
    embedding_client: Any = None
    preprocessor: Any = None
    knowledge_graph: Any = None
    config: Any = None
    agent_loop: Any = None
    adaptation_client: Any = None
    custom: dict = field(default_factory=dict)


async def initialize_llm_core(
    dependencies: AgentDependencies,
) -> None:
    """Initialize LLM Core.

    Args:
        dependencies: Dependencies container to update
    """
    try:
        from llm_core import LLMCore, get_llm_config

        llm_config = get_llm_config()
        dependencies.llm_core = LLMCore(llm_config)
        await dependencies.llm_core.initialize()
        logger.info(f"LLM Core initialized: {llm_config.provider}/{llm_config.model}")
    except Exception as e:
        logger.warning(f"Failed to initialize LLM Core: {e}")
        dependencies.llm_core = None


async def initialize_mcp_client(
    dependencies: AgentDependencies,
    gateway_url: str,
) -> None:
    """Initialize MCP Client Manager.

    Args:
        dependencies: Dependencies container to update
        gateway_url: MCP Gateway URL
    """
    try:
        from mcp_utils import MCPClientManager, MCPClientConfig, MCPManagerConfig

        dependencies.mcp_manager = MCPClientManager(MCPManagerConfig())

        gateway_config = MCPClientConfig(
            name="mcp-gateway",
            transport_type="streamable-http",
            server_url=gateway_url,
            request_timeout=30.0,
        )
        await dependencies.mcp_manager.register_server("mcp-gateway", gateway_config)
        logger.info(f"MCP Client connected to: {gateway_url}")
    except Exception as e:
        logger.warning(f"Failed to initialize MCP Client: {e}")
        dependencies.mcp_manager = None


async def initialize_integrations(
    dependencies: AgentDependencies,
    agent_id: str,
    kb_search_strategy: str = "prefetch_plus_llm",
    kb_max_additional_searches: int = 2,
) -> None:
    """Initialize Memory, Preprocessor, and Knowledge Graph.

    Args:
        dependencies: Dependencies container to update
        agent_id: Agent identifier (e.g., "sd", "ttnt")
        kb_search_strategy: KB search strategy
        kb_max_additional_searches: Max additional KB searches
    """
    # Initialize Embedding Client for Semantic Memory
    embedding_client = None
    try:
        from llm_core.embedding import EmbeddingClient, EmbeddingConfig

        embedding_config = EmbeddingConfig()
        embedding_client = EmbeddingClient(embedding_config)
        await embedding_client.initialize()
        dependencies.embedding_client = embedding_client
        logger.info(
            f"Embedding client initialized: {embedding_config.provider}/{embedding_config.model}"
        )
    except ImportError as e:
        logger.info(f"Embedding client not available (llm_core.embedding not found): {e}")
        embedding_client = None
    except Exception as e:
        logger.warning(f"Failed to initialize Embedding client: {e}")
        embedding_client = None

    # Initialize Memory Manager using agent_commons.memory
    try:
        from agent_commons.memory import AgentMemoryAdapter, MemoryConfig, MongoMemoryStore
        import os

        memory_config = MemoryConfig(
            cleanup_interval=600,  # 10 minutes
            short_term_capacity=50,
            short_term_ttl=3600,  # 1 hour
            working_memory_capacity=100,  # Working memory items
            consolidation_threshold=0.6,  # Lower threshold for long-term storage
        )

        # Try to initialize MongoDB store for long-term memory persistence
        memory_store = None
        if os.getenv("MONGODB_URI"):
            try:
                from motor.motor_asyncio import AsyncIOMotorClient
                from database import get_db_config

                db_config = get_db_config()
                mongo_client = AsyncIOMotorClient(db_config.mongodb_uri)
                db = mongo_client[db_config.database_name]
                memory_store = MongoMemoryStore(
                    collection=f"agent_memories_{agent_id}",
                    database=db,
                )
                logger.info(f"MongoDB store initialized for long-term memory (agent={agent_id})")
            except Exception as mongo_err:
                logger.info(f"MongoDB not available for long-term memory: {mongo_err}")
                memory_store = None

        dependencies.memory_manager = AgentMemoryAdapter(
            session_id="",  # Will be set per-request
            agent_id=agent_id,
            config=memory_config,
            store=memory_store,  # MongoDB store for persistence (optional)
            embedding_fn=embedding_client,  # Embedding client for semantic search
        )
        await dependencies.memory_manager.start()
        logger.info(
            f"Memory Manager initialized (agent={agent_id}, "
            f"store={'MongoDB' if memory_store else 'In-Memory'}, "
            f"embeddings={'enabled' if embedding_client else 'disabled'})"
        )

    except Exception as e:
        logger.warning(f"Failed to initialize Memory Manager: {e}")
        dependencies.memory_manager = None

    # Initialize Preprocessor and KnowledgeGraph from integration package (optional)
    try:
        from integration import (
            AgentPreprocessor,
            PreprocessorConfig,
            AgentKnowledgeGraph,
            KnowledgeGraphConfig,
        )

        # Preprocessor
        preprocessor_config = PreprocessorConfig(
            intent_detection_mode="hybrid",
            kb_search_strategy=kb_search_strategy,
            kb_max_additional_searches=kb_max_additional_searches,
        )
        dependencies.preprocessor = AgentPreprocessor(
            config=preprocessor_config,
            mcp_client=dependencies.mcp_manager,
            llm_client=dependencies.llm_core,
            subject=agent_id,
        )
        logger.info("Preprocessor initialized")

        # Knowledge Graph
        kg_config = KnowledgeGraphConfig(
            enabled=True,
            entity_linking_threshold=0.7,
            max_traversal_depth=3,
        )
        dependencies.knowledge_graph = AgentKnowledgeGraph(
            config=kg_config,
            agent_id=agent_id,
        )
        logger.info("Knowledge Graph initialized")

    except ImportError as e:
        logger.info(f"Integration package not available (Preprocessor/KG disabled): {e}")
        dependencies.preprocessor = None
        dependencies.knowledge_graph = None
    except Exception as e:
        logger.warning(f"Failed to initialize Preprocessor/KG: {e}")
        dependencies.preprocessor = None
        dependencies.knowledge_graph = None


async def initialize_adaptation_client(
    dependencies: AgentDependencies,
    service_url: str,
    enabled: bool = True,
    timeout: float = 5.0,
) -> None:
    """Initialize Adaptation Client for Learning & Adaptation Service.

    Args:
        dependencies: Dependencies container to update
        service_url: Learning & Adaptation Service URL
        enabled: Whether adaptation is enabled
        timeout: Request timeout in seconds
    """
    if not enabled:
        logger.info("Adaptation client disabled")
        dependencies.adaptation_client = None
        return

    try:
        from agent_commons.core.adaptation import AdaptationClient

        dependencies.adaptation_client = AdaptationClient(
            service_url=service_url,
            timeout=timeout,
            enabled=enabled,
        )

        # Check health
        is_healthy = await dependencies.adaptation_client.health_check()
        if is_healthy:
            logger.info(f"Adaptation client initialized: {service_url}")
        else:
            logger.warning(f"Adaptation service not healthy at {service_url}, client still active")

    except Exception as e:
        logger.warning(f"Failed to initialize Adaptation client: {e}")
        dependencies.adaptation_client = None


async def cleanup_dependencies(dependencies: AgentDependencies) -> None:
    """Cleanup all dependencies.

    Args:
        dependencies: Dependencies to cleanup
    """
    if dependencies.adaptation_client:
        try:
            await dependencies.adaptation_client.close()
            logger.info("Adaptation client closed")
        except Exception as e:
            logger.warning(f"Error closing Adaptation client: {e}")

    if dependencies.memory_manager:
        try:
            await dependencies.memory_manager.stop()
            logger.info("Memory Manager stopped")
        except Exception as e:
            logger.warning(f"Error stopping Memory Manager: {e}")

    if dependencies.embedding_client:
        try:
            await dependencies.embedding_client.close()
            logger.info("Embedding client closed")
        except Exception as e:
            logger.warning(f"Error closing Embedding client: {e}")

    if dependencies.mcp_manager:
        try:
            await dependencies.mcp_manager.disconnect_all()
            logger.info("MCP Client disconnected")
        except Exception as e:
            logger.warning(f"Error disconnecting MCP Client: {e}")

    if dependencies.llm_core:
        try:
            await dependencies.llm_core.close()
            logger.info("LLM Core closed")
        except Exception as e:
            logger.warning(f"Error closing LLM Core: {e}")


def create_agent_lifespan(
    agent_name: str,
    get_config: Callable[[], Any],
    setup_agent_loop: Callable[[AgentDependencies], Any],
    on_startup: Optional[Callable[[AgentDependencies], None]] = None,
    on_shutdown: Optional[Callable[[AgentDependencies], None]] = None,
):
    """Create a lifespan context manager for an agent.

    This factory creates a consistent lifespan pattern that:
    1. Loads configuration
    2. Initializes LLM Core
    3. Initializes MCP Client
    4. Initializes integrations (Memory, Preprocessor, KG)
    5. Sets up the agent loop
    6. Cleans up on shutdown

    Args:
        agent_name: Agent name for logging (e.g., "SD Agent")
        get_config: Function to get agent configuration
        setup_agent_loop: Function to create agent loop from dependencies
        on_startup: Optional custom startup hook
        on_shutdown: Optional custom shutdown hook

    Returns:
        AsyncContextManager for FastAPI lifespan

    Example:
        from agent_commons import create_agent_lifespan, AgentDependencies

        def setup_sd_loop(deps: AgentDependencies) -> SDAgentLoop:
            return SDAgentLoop(
                llm_core=deps.llm_core,
                mcp_client=deps.mcp_manager,
                config=deps.config,
                memory_manager=deps.memory_manager,
                preprocessor=deps.preprocessor,
                knowledge_graph=deps.knowledge_graph,
                adaptation_client=deps.adaptation_client,  # Learning & Adaptation
            )

        lifespan = create_agent_lifespan(
            agent_name="SD Agent",
            get_config=get_config,
            setup_agent_loop=setup_sd_loop,
        )

        app = FastAPI(lifespan=lifespan)
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        dependencies = AgentDependencies()

        logger.info(f"Starting {agent_name} service...")

        # Load configuration
        config = get_config()
        dependencies.config = config
        logger.info(f"Loaded config: {getattr(config, 'subject_code', 'unknown')}")

        # Initialize core components
        await initialize_llm_core(dependencies)

        mcp_gateway_url = getattr(config, "mcp_gateway_url", "http://mcp-gateway:8001/mcp")
        await initialize_mcp_client(dependencies, mcp_gateway_url)

        # Initialize integrations
        agent_id = getattr(config, "subject_code", "agent")
        kb_search_strategy = getattr(config, "kb_search_strategy", "prefetch_plus_llm")
        kb_max_additional_searches = getattr(config, "kb_max_additional_searches", 2)
        await initialize_integrations(
            dependencies,
            agent_id=agent_id,
            kb_search_strategy=kb_search_strategy,
            kb_max_additional_searches=kb_max_additional_searches,
        )

        # Initialize Adaptation Client (Learning & Adaptation Service)
        adaptation_enabled = getattr(config, "adaptation_enabled", True)
        adaptation_service_url = getattr(
            config, "adaptation_service_url", "http://learning-adaptation:8020"
        )
        adaptation_timeout = getattr(config, "adaptation_timeout", 5.0)
        await initialize_adaptation_client(
            dependencies,
            service_url=adaptation_service_url,
            enabled=adaptation_enabled,
            timeout=adaptation_timeout,
        )

        # Setup agent loop
        if dependencies.llm_core:
            dependencies.agent_loop = setup_agent_loop(dependencies)
            logger.info(
                f"Agent loop initialized - Memory: {dependencies.memory_manager is not None}, "
                f"Preprocessor: {dependencies.preprocessor is not None}, "
                f"KG: {dependencies.knowledge_graph is not None}, "
                f"Adaptation: {dependencies.adaptation_client is not None}"
            )
        else:
            logger.warning("Agent loop not initialized - LLM Core not available")

        # Custom startup hook
        if on_startup:
            try:
                on_startup(dependencies)
            except Exception as e:
                logger.warning(f"Custom startup hook failed: {e}")

        # Store dependencies in app state for access in endpoints
        app.state.dependencies = dependencies

        yield

        # Shutdown
        logger.info(f"Shutting down {agent_name} service...")

        # Custom shutdown hook
        if on_shutdown:
            try:
                on_shutdown(dependencies)
            except Exception as e:
                logger.warning(f"Custom shutdown hook failed: {e}")

        await cleanup_dependencies(dependencies)

    return lifespan


def get_dependencies(app: FastAPI) -> AgentDependencies:
    """Get agent dependencies from FastAPI app state.

    Args:
        app: FastAPI application

    Returns:
        AgentDependencies instance

    Raises:
        RuntimeError: If dependencies not initialized
    """
    if not hasattr(app.state, "dependencies"):
        raise RuntimeError("Agent dependencies not initialized. Ensure lifespan is configured.")
    return app.state.dependencies
