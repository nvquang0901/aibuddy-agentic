"""Main application entry point for AI Buddy Agentic."""

import asyncio
import logging
import os
from typing import Optional
from contextlib import asynccontextmanager

from src import __version__
from src.llm import LLMCore, LLMConfig, OpenAIConfig
from src.database import DatabaseConnection, DatabaseConfig, SessionRepository, ConversationRepository
from src.mcp_client import MCPClientManager, MCPManagerConfig
from src.normalization import NormalizationPipeline, NormalizationConfig
from src.agent import AgentLoop, AgentLoopConfig
from src.context import ContextManager, ContextConfig
from src.tools import create_all_tools, ToolsConfig
from src.retrieval import ToolSearch, RetrievalConfig, ToolDocument

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class AIBuddyAgent:
    """Main AI Buddy Agent class that orchestrates all components."""

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
        db_config: Optional[DatabaseConfig] = None,
        agent_config: Optional[AgentLoopConfig] = None,
        context_config: Optional[ContextConfig] = None,
        retrieval_config: Optional[RetrievalConfig] = None,
        tools_config: Optional[ToolsConfig] = None,
    ):
        """Initialize AI Buddy Agent.

        Args:
            llm_config: LLM configuration
            db_config: Database configuration
            agent_config: Agent loop configuration
            context_config: Context management configuration
            retrieval_config: Tool retrieval configuration
            tools_config: Tools configuration
        """
        # Configurations
        self.llm_config = llm_config or LLMConfig()
        self.db_config = db_config or DatabaseConfig()
        self.agent_config = agent_config or AgentLoopConfig()
        self.context_config = context_config or ContextConfig()
        self.retrieval_config = retrieval_config or RetrievalConfig()
        self.tools_config = tools_config or ToolsConfig()

        # Components (initialized lazily)
        self._llm: Optional[LLMCore] = None
        self._db: Optional[DatabaseConnection] = None
        self._mcp_manager: Optional[MCPClientManager] = None
        self._normalizer: Optional[NormalizationPipeline] = None
        self._agent_loop: Optional[AgentLoop] = None
        self._context_manager: Optional[ContextManager] = None
        self._tool_search: Optional[ToolSearch] = None

        self._initialized = False

    async def initialize(self) -> None:
        """Initialize all components."""
        if self._initialized:
            return

        logger.info(f"Initializing AI Buddy Agent v{__version__}")

        # Initialize LLM
        self._llm = LLMCore(self.llm_config)
        logger.info("LLM Core initialized")

        # Initialize Database
        self._db = DatabaseConnection(self.db_config)
        await self._db.connect()
        logger.info("Database connected")

        # Initialize Normalizer
        self._normalizer = NormalizationPipeline()
        logger.info("Normalization pipeline initialized")

        # Initialize Context Manager
        self._context_manager = ContextManager(self.context_config, self._llm)
        logger.info("Context manager initialized")

        # Initialize MCP Client Manager
        self._mcp_manager = MCPClientManager()
        logger.info("MCP client manager initialized")

        # Initialize Tool Search
        self._tool_search = ToolSearch(self.retrieval_config)
        await self._tool_search.initialize()
        logger.info("Tool search initialized")

        # Register built-in tools
        await self._register_builtin_tools()

        # Initialize Agent Loop
        self._agent_loop = AgentLoop(
            config=self.agent_config,
            llm=self._llm,
            mcp_manager=self._mcp_manager,
        )
        logger.info("Agent loop initialized")

        self._initialized = True
        logger.info("AI Buddy Agent fully initialized")

    async def _register_builtin_tools(self) -> None:
        """Register built-in tools and index them for retrieval."""
        tools = create_all_tools(self.tools_config)

        for tool in tools:
            # Index tool for retrieval
            tool_doc = ToolDocument(
                tool_name=tool.name,
                description=tool.description,
                examples=getattr(tool, "examples", []),
                categories=getattr(tool, "categories", []),
            )
            await self._tool_search.index_tool(tool_doc)

        logger.info(f"Registered {len(tools)} built-in tools")

    async def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
    ) -> str:
        """Process a chat message.

        Args:
            message: User message
            session_id: Optional session ID for conversation tracking

        Returns:
            Agent response
        """
        if not self._initialized:
            await self.initialize()

        # Normalize input
        normalized = self._normalizer.process(message)
        logger.debug(f"Normalized query: {normalized.cleaned_text}")

        # Find relevant tools
        retrieval_result = await self._tool_search.search(
            normalized.cleaned_text,
            top_k=5,
        )
        relevant_tools = [r.tool_name for r in retrieval_result.results]
        logger.debug(f"Relevant tools: {relevant_tools}")

        # Manage context
        context_result = await self._context_manager.add_message(
            role="user",
            content=normalized.cleaned_text,
        )

        # Run agent loop
        result = await self._agent_loop.run(
            query=normalized.cleaned_text,
            context={
                "session_id": session_id,
                "language": normalized.language,
                "intent": normalized.intent,
                "entities": [e.dict() for e in normalized.entities],
                "relevant_tools": relevant_tools,
            },
        )

        # Add response to context
        await self._context_manager.add_message(
            role="assistant",
            content=result.final_answer,
        )

        return result.final_answer

    async def close(self) -> None:
        """Close all connections and cleanup resources."""
        logger.info("Shutting down AI Buddy Agent")

        if self._tool_search:
            self._tool_search.close()

        if self._mcp_manager:
            await self._mcp_manager.close()

        if self._db:
            self._db.close()

        self._initialized = False
        logger.info("AI Buddy Agent shut down complete")

    @asynccontextmanager
    async def session(self):
        """Context manager for agent session."""
        await self.initialize()
        try:
            yield self
        finally:
            await self.close()


async def main():
    """Main entry point for running the agent."""
    # Load configuration from environment
    llm_config = LLMConfig(
        openai=OpenAIConfig(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model=os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini")),
        ),
        default_provider="openai",
    )

    db_config = DatabaseConfig(
        uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        database=os.getenv("MONGODB_DATABASE", "ai_buddy"),
    )

    tools_config = ToolsConfig(
        weather_api_key=os.getenv("WEATHER_API_KEY"),
        scorm_api_url=os.getenv("SCORM_API_URL"),
        scorm_api_key=os.getenv("SCORM_API_KEY"),
    )

    # Create and run agent
    agent = AIBuddyAgent(
        llm_config=llm_config,
        db_config=db_config,
        tools_config=tools_config,
    )

    async with agent.session():
        print(f"AI Buddy Agent v{__version__} ready!")
        print("Type 'quit' to exit.\n")

        while True:
            try:
                user_input = input("You: ").strip()
                if user_input.lower() in ("quit", "exit", "q"):
                    print("Goodbye!")
                    break

                if not user_input:
                    continue

                response = await agent.chat(user_input)
                print(f"Agent: {response}\n")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                print(f"Error: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
