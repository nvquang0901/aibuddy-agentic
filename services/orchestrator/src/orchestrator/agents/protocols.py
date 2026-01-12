"""Agent management protocol/interface."""

from typing import Dict, List, Optional, Protocol, Set

from orchestrator.agents.status import AgentStatus
from orchestrator.config import AgentEndpoint


class IAgentManager(Protocol):
    """Interface for agent management."""

    async def register(self, config: AgentEndpoint) -> None:
        """Register an agent.

        Args:
            config: Agent endpoint configuration
        """
        ...

    async def fetch_metadata(self, name: str) -> None:
        """Fetch agent metadata.

        Args:
            name: Agent name
        """
        ...

    def get_agent(self, name: str) -> Optional[AgentStatus]:
        """Get agent by name.

        Args:
            name: Agent name

        Returns:
            AgentStatus or None if not found
        """
        ...

    def get_all_agents(self) -> List[AgentStatus]:
        """Get all registered agents.

        Returns:
            List of all AgentStatus
        """
        ...

    def get_healthy_agents(self) -> List[AgentStatus]:
        """Get all healthy agents.

        Returns:
            List of healthy AgentStatus
        """
        ...

    def get_healthy_names(self) -> Set[str]:
        """Get names of healthy agents.

        Returns:
            Set of healthy agent names
        """
        ...

    @property
    def agents(self) -> Dict[str, AgentStatus]:
        """Get agents dictionary.

        Returns:
            Dict mapping agent name to AgentStatus
        """
        ...
