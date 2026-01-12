"""Agent Card - Standardized agent metadata and capabilities."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type

import structlog
from pydantic import BaseModel

from agent_communication.models import (
    AgentCard,
    AgentEndpoint,
    AgentStatus,
    Capability,
    CapabilityType,
)

logger = structlog.get_logger(__name__)


class AgentCardBuilder:
    """Builder for creating agent cards."""

    def __init__(self, name: str):
        """Initialize builder.

        Args:
            name: Agent name
        """
        self._card = AgentCard(name=name)

    def with_id(self, id: str) -> "AgentCardBuilder":
        """Set agent ID."""
        self._card.id = id
        return self

    def with_version(self, version: str) -> "AgentCardBuilder":
        """Set version."""
        self._card.version = version
        return self

    def with_description(self, description: str) -> "AgentCardBuilder":
        """Set description."""
        self._card.description = description
        return self

    def with_type(self, agent_type: str) -> "AgentCardBuilder":
        """Set agent type."""
        self._card.agent_type = agent_type
        return self

    def with_roles(self, *roles: str) -> "AgentCardBuilder":
        """Add roles."""
        self._card.roles.extend(roles)
        return self

    def with_endpoint(
        self,
        host: str,
        port: int,
        protocol: str = "http",
        path: str = "/",
        health_path: str = "/health",
    ) -> "AgentCardBuilder":
        """Add an endpoint."""
        self._card.endpoints.append(
            AgentEndpoint(
                protocol=protocol,
                host=host,
                port=port,
                path=path,
                health_path=health_path,
            )
        )
        return self

    def with_capability(
        self,
        name: str,
        type: CapabilityType,
        description: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> "AgentCardBuilder":
        """Add a capability."""
        self._card.capabilities.append(
            Capability(
                name=name,
                type=type,
                description=description,
                parameters=parameters or {},
                **kwargs,
            )
        )
        return self

    def with_tool(
        self,
        name: str,
        description: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> "AgentCardBuilder":
        """Add a tool capability."""
        return self.with_capability(
            name=name,
            type=CapabilityType.TOOL,
            description=description,
            parameters=parameters,
        )

    def with_skill(
        self,
        name: str,
        description: Optional[str] = None,
    ) -> "AgentCardBuilder":
        """Add a skill capability."""
        return self.with_capability(
            name=name,
            type=CapabilityType.SKILL,
            description=description,
        )

    def with_domain(
        self,
        name: str,
        description: Optional[str] = None,
    ) -> "AgentCardBuilder":
        """Add a domain expertise."""
        return self.with_capability(
            name=name,
            type=CapabilityType.DOMAIN,
            description=description,
        )

    def with_constraints(
        self,
        max_concurrent_tasks: Optional[int] = None,
        max_message_size_kb: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> "AgentCardBuilder":
        """Set constraints."""
        if max_concurrent_tasks is not None:
            self._card.max_concurrent_tasks = max_concurrent_tasks
        if max_message_size_kb is not None:
            self._card.max_message_size_kb = max_message_size_kb
        if timeout_seconds is not None:
            self._card.timeout_seconds = timeout_seconds
        return self

    def with_trust_level(self, level: int) -> "AgentCardBuilder":
        """Set trust level (0-10)."""
        self._card.trust_level = min(10, max(0, level))
        return self

    def with_authentication(self, required: bool = True) -> "AgentCardBuilder":
        """Set authentication requirement."""
        self._card.requires_authentication = required
        return self

    def with_owner(self, owner: str, organization: Optional[str] = None) -> "AgentCardBuilder":
        """Set owner info."""
        self._card.owner = owner
        self._card.organization = organization
        return self

    def with_tags(self, *tags: str) -> "AgentCardBuilder":
        """Add tags."""
        self._card.tags.extend(tags)
        return self

    def with_metadata(self, **metadata) -> "AgentCardBuilder":
        """Add metadata."""
        self._card.metadata.update(metadata)
        return self

    def build(self) -> AgentCard:
        """Build the agent card."""
        self._card.updated_at = datetime.utcnow()
        return self._card


class AgentCardManager:
    """Manage agent cards."""

    def __init__(self):
        """Initialize manager."""
        self._cards: Dict[str, AgentCard] = {}
        self._listeners: List[Callable] = []

    def register(self, card: AgentCard) -> AgentCard:
        """Register an agent card.

        Args:
            card: Agent card to register

        Returns:
            Registered card
        """
        card.updated_at = datetime.utcnow()
        card.last_seen_at = datetime.utcnow()
        self._cards[card.id] = card

        logger.info(
            "Agent card registered",
            agent_id=card.id,
            agent_name=card.name,
            capabilities=len(card.capabilities),
        )

        self._notify_listeners("registered", card)
        return card

    def unregister(self, agent_id: str) -> Optional[AgentCard]:
        """Unregister an agent card.

        Args:
            agent_id: Agent ID

        Returns:
            Removed card or None
        """
        card = self._cards.pop(agent_id, None)
        if card:
            logger.info("Agent card unregistered", agent_id=agent_id)
            self._notify_listeners("unregistered", card)
        return card

    def get(self, agent_id: str) -> Optional[AgentCard]:
        """Get agent card by ID.

        Args:
            agent_id: Agent ID

        Returns:
            AgentCard or None
        """
        return self._cards.get(agent_id)

    def get_by_name(self, name: str) -> Optional[AgentCard]:
        """Get agent card by name.

        Args:
            name: Agent name

        Returns:
            AgentCard or None
        """
        for card in self._cards.values():
            if card.name == name:
                return card
        return None

    def list_all(self) -> List[AgentCard]:
        """List all registered agent cards.

        Returns:
            List of agent cards
        """
        return list(self._cards.values())

    def update(self, card: AgentCard) -> AgentCard:
        """Update an agent card.

        Args:
            card: Updated card

        Returns:
            Updated card
        """
        if card.id not in self._cards:
            raise ValueError(f"Agent not registered: {card.id}")

        card.updated_at = datetime.utcnow()
        self._cards[card.id] = card

        logger.debug("Agent card updated", agent_id=card.id)
        self._notify_listeners("updated", card)
        return card

    def update_status(self, agent_id: str, status: AgentStatus) -> Optional[AgentCard]:
        """Update agent status.

        Args:
            agent_id: Agent ID
            status: New status

        Returns:
            Updated card or None
        """
        card = self._cards.get(agent_id)
        if card:
            old_status = card.status
            card.status = status
            card.updated_at = datetime.utcnow()
            card.last_seen_at = datetime.utcnow()

            if old_status != status:
                logger.info(
                    "Agent status changed",
                    agent_id=agent_id,
                    old_status=old_status.value,
                    new_status=status.value,
                )
                self._notify_listeners("status_changed", card)

        return card

    def update_load(self, agent_id: str, load: float) -> Optional[AgentCard]:
        """Update agent load.

        Args:
            agent_id: Agent ID
            load: New load (0-1)

        Returns:
            Updated card or None
        """
        card = self._cards.get(agent_id)
        if card:
            card.load = min(1.0, max(0.0, load))
            card.updated_at = datetime.utcnow()
            card.last_seen_at = datetime.utcnow()
        return card

    def heartbeat(self, agent_id: str) -> Optional[AgentCard]:
        """Record heartbeat from agent.

        Args:
            agent_id: Agent ID

        Returns:
            Updated card or None
        """
        card = self._cards.get(agent_id)
        if card:
            card.last_seen_at = datetime.utcnow()
            if card.status == AgentStatus.OFFLINE:
                card.status = AgentStatus.ONLINE
                self._notify_listeners("online", card)
        return card

    def find_by_capability(
        self,
        capability_name: str,
        only_available: bool = True,
    ) -> List[AgentCard]:
        """Find agents with a specific capability.

        Args:
            capability_name: Capability name
            only_available: Only return available agents

        Returns:
            List of matching agent cards
        """
        results = []
        for card in self._cards.values():
            if only_available and not card.is_available:
                continue
            if card.has_capability(capability_name):
                results.append(card)
        return results

    def find_by_type(
        self,
        agent_type: str,
        only_available: bool = True,
    ) -> List[AgentCard]:
        """Find agents of a specific type.

        Args:
            agent_type: Agent type
            only_available: Only return available agents

        Returns:
            List of matching agent cards
        """
        results = []
        for card in self._cards.values():
            if only_available and not card.is_available:
                continue
            if card.agent_type == agent_type:
                results.append(card)
        return results

    def find_by_role(
        self,
        role: str,
        only_available: bool = True,
    ) -> List[AgentCard]:
        """Find agents with a specific role.

        Args:
            role: Role name
            only_available: Only return available agents

        Returns:
            List of matching agent cards
        """
        results = []
        for card in self._cards.values():
            if only_available and not card.is_available:
                continue
            if role in card.roles:
                results.append(card)
        return results

    def add_listener(self, callback: Callable):
        """Add event listener.

        Args:
            callback: Callback function(event_type, card)
        """
        self._listeners.append(callback)

    def _notify_listeners(self, event_type: str, card: AgentCard):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                listener(event_type, card)
            except Exception as e:
                logger.warning(f"Listener error: {e}")

    def export_to_json(self, agent_id: str) -> Optional[str]:
        """Export agent card to JSON.

        Args:
            agent_id: Agent ID

        Returns:
            JSON string or None
        """
        card = self._cards.get(agent_id)
        if card:
            return card.model_dump_json(indent=2)
        return None

    def export_to_file(self, agent_id: str, path: Path) -> bool:
        """Export agent card to file.

        Args:
            agent_id: Agent ID
            path: File path

        Returns:
            True if successful
        """
        json_str = self.export_to_json(agent_id)
        if json_str:
            path.write_text(json_str)
            return True
        return False

    def import_from_json(self, json_str: str) -> AgentCard:
        """Import agent card from JSON.

        Args:
            json_str: JSON string

        Returns:
            Imported card
        """
        card = AgentCard.model_validate_json(json_str)
        return self.register(card)

    def import_from_file(self, path: Path) -> AgentCard:
        """Import agent card from file.

        Args:
            path: File path

        Returns:
            Imported card
        """
        json_str = path.read_text()
        return self.import_from_json(json_str)

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about registered agents.

        Returns:
            Statistics dict
        """
        total = len(self._cards)
        by_status = {}
        by_type = {}
        total_capabilities = 0

        for card in self._cards.values():
            # Count by status
            status = card.status.value
            by_status[status] = by_status.get(status, 0) + 1

            # Count by type
            by_type[card.agent_type] = by_type.get(card.agent_type, 0) + 1

            # Count capabilities
            total_capabilities += len(card.capabilities)

        return {
            "total_agents": total,
            "by_status": by_status,
            "by_type": by_type,
            "total_capabilities": total_capabilities,
            "avg_capabilities": total_capabilities / total if total > 0 else 0,
        }


# Global manager
_default_manager: Optional[AgentCardManager] = None


def get_card_manager() -> AgentCardManager:
    """Get the global agent card manager.

    Returns:
        AgentCardManager instance
    """
    global _default_manager
    if _default_manager is None:
        _default_manager = AgentCardManager()
    return _default_manager


def create_agent_card(name: str) -> AgentCardBuilder:
    """Create a new agent card builder.

    Args:
        name: Agent name

    Returns:
        AgentCardBuilder
    """
    return AgentCardBuilder(name)


def register_agent(card: AgentCard) -> AgentCard:
    """Register an agent card globally.

    Args:
        card: Agent card

    Returns:
        Registered card
    """
    return get_card_manager().register(card)


def get_agent(agent_id: str) -> Optional[AgentCard]:
    """Get agent card by ID.

    Args:
        agent_id: Agent ID

    Returns:
        AgentCard or None
    """
    return get_card_manager().get(agent_id)


def reset_card_manager() -> None:
    """Reset the global card manager for test isolation."""
    global _default_manager
    _default_manager = None
