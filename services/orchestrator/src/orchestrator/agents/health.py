"""Agent health check functionality."""

import asyncio
import logging
from typing import Dict, Optional

import httpx

from orchestrator.agents.status import AgentStatus

logger = logging.getLogger(__name__)


class HealthChecker:
    """Manages agent health checks."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        check_interval: float = 30.0,
    ):
        """Initialize health checker.

        Args:
            client: httpx AsyncClient for making requests
            check_interval: Interval between health checks in seconds
        """
        self.client = client
        self.check_interval = check_interval
        self._health_task: Optional[asyncio.Task] = None

    async def check_agent(self, agent: AgentStatus) -> bool:
        """Check single agent health.

        Args:
            agent: Agent to check

        Returns:
            True if agent is healthy
        """
        try:
            response = await self.client.get(f"{agent.url}/health")
            agent.healthy = response.status_code == 200
            agent.error = None
        except Exception as e:
            agent.healthy = False
            agent.error = str(e)

        return agent.healthy

    async def check_all(self, agents: Dict[str, AgentStatus]) -> None:
        """Check all agents health.

        Args:
            agents: Dict of agents to check
        """
        for agent in agents.values():
            await self.check_agent(agent)

    async def start_health_loop(
        self, agents: Dict[str, AgentStatus]
    ) -> asyncio.Task:
        """Start periodic health check loop.

        Args:
            agents: Dict of agents to monitor

        Returns:
            The health check task
        """
        async def _health_loop():
            while True:
                await asyncio.sleep(self.check_interval)
                await self.check_all(agents)

        self._health_task = asyncio.create_task(_health_loop())
        return self._health_task

    def stop_health_loop(self) -> None:
        """Stop the health check loop."""
        if self._health_task:
            self._health_task.cancel()
            self._health_task = None
