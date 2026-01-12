"""Agent manager for lifecycle and registration."""

import logging
from typing import Dict, List, Optional, Set

import httpx

from orchestrator.agents.status import AgentStatus
from orchestrator.agents.health import HealthChecker
from orchestrator.config import OrchestratorConfig, AgentEndpoint

logger = logging.getLogger(__name__)


class AgentManager:
    """Manages agent lifecycle and registration."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        config: OrchestratorConfig,
    ):
        """Initialize agent manager.

        Args:
            client: httpx AsyncClient for making requests
            config: Orchestrator configuration
        """
        self._agents: Dict[str, AgentStatus] = {}
        self._client = client
        self._config = config
        self._health_checker = HealthChecker(
            client, config.health_check_interval
        )

    @property
    def agents(self) -> Dict[str, AgentStatus]:
        """Get agents dictionary."""
        return self._agents

    async def register(self, config: AgentEndpoint) -> None:
        """Register an agent.

        Args:
            config: Agent endpoint configuration
        """
        self._agents[config.name] = AgentStatus(
            name=config.name,
            url=config.url,
        )
        logger.info(f"Registered agent: {config.name}")

        # Fetch metadata
        await self.fetch_metadata(config.name)

    async def register_all(self) -> None:
        """Register all enabled agents from config."""
        for agent_config in self._config.agents:
            if agent_config.enabled:
                await self.register(agent_config)

    async def fetch_metadata(self, name: str) -> None:
        """Fetch agent metadata.

        Args:
            name: Agent name
        """
        agent = self._agents.get(name)
        if not agent:
            return

        try:
            response = await self._client.get(f"{agent.url}/metadata")
            if response.status_code == 200:
                agent.metadata = response.json()
                agent.healthy = True
                agent.error = None
        except Exception as e:
            agent.healthy = False
            agent.error = str(e)
            logger.warning(f"Failed to fetch metadata for {name}: {e}")

    def get_agent(self, name: str) -> Optional[AgentStatus]:
        """Get agent by name.

        Args:
            name: Agent name

        Returns:
            AgentStatus or None if not found
        """
        return self._agents.get(name)

    def get_all_agents(self) -> List[AgentStatus]:
        """Get all registered agents.

        Returns:
            List of all AgentStatus
        """
        return list(self._agents.values())

    def get_healthy_agents(self) -> List[AgentStatus]:
        """Get all healthy agents.

        Returns:
            List of healthy AgentStatus
        """
        return [a for a in self._agents.values() if a.healthy]

    def get_healthy_names(self) -> Set[str]:
        """Get names of healthy agents.

        Returns:
            Set of healthy agent names
        """
        return {a.name for a in self._agents.values() if a.healthy}

    async def start_health_checks(self) -> None:
        """Start periodic health check loop."""
        await self._health_checker.start_health_loop(self._agents)

    def stop_health_checks(self) -> None:
        """Stop the health check loop."""
        self._health_checker.stop_health_loop()

    async def check_agent_health(self, name: str) -> bool:
        """Check health of a specific agent.

        Args:
            name: Agent name

        Returns:
            True if agent is healthy
        """
        agent = self._agents.get(name)
        if not agent:
            return False
        return await self._health_checker.check_agent(agent)
