"""Discovery Service - Enhanced agent discovery."""

import asyncio
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set

import httpx
import structlog
from pydantic import BaseModel, Field

from agent_communication.models import (
    AgentCard,
    AgentStatus,
    AgentEndpoint,
    Capability,
    CapabilityType,
    DiscoveryQuery,
    DiscoveryResult,
    Message,
    MessageType,
)
from agent_communication.bus import MessageBus, get_message_bus
from agent_communication.card import AgentCardManager, get_card_manager

logger = structlog.get_logger(__name__)


class DiscoveryConfig(BaseModel):
    """Discovery service configuration."""

    # Health check settings
    health_check_interval: float = Field(default=30.0)
    health_check_timeout: float = Field(default=5.0)
    unhealthy_threshold: int = Field(default=3)
    healthy_threshold: int = Field(default=1)

    # Discovery settings
    discovery_timeout: float = Field(default=10.0)
    cache_ttl: float = Field(default=60.0)

    # Broadcast discovery
    broadcast_discovery: bool = Field(default=True)
    broadcast_interval: float = Field(default=60.0)

    # Cleanup
    stale_agent_timeout: float = Field(default=300.0)
    cleanup_interval: float = Field(default=60.0)


class HealthCheckResult(BaseModel):
    """Result of health check."""

    agent_id: str
    healthy: bool
    latency_ms: float = 0.0
    error: Optional[str] = None
    checked_at: datetime = Field(default_factory=datetime.utcnow)


class AgentDiscoveryService:
    """Service for discovering and monitoring agents."""

    def __init__(
        self,
        config: Optional[DiscoveryConfig] = None,
        card_manager: Optional[AgentCardManager] = None,
        bus: Optional[MessageBus] = None,
    ):
        """Initialize discovery service.

        Args:
            config: Discovery configuration
            card_manager: Agent card manager
            bus: Message bus
        """
        self.config = config or DiscoveryConfig()
        self.card_manager = card_manager or get_card_manager()
        self.bus = bus or get_message_bus()

        self._health_status: Dict[str, List[HealthCheckResult]] = {}
        self._failure_counts: Dict[str, int] = {}
        self._success_counts: Dict[str, int] = {}
        self._cache: Dict[str, DiscoveryResult] = {}
        self._cache_times: Dict[str, datetime] = {}

        self._running = False
        self._health_task: Optional[asyncio.Task] = None
        self._discovery_task: Optional[asyncio.Task] = None
        self._cleanup_task: Optional[asyncio.Task] = None

        self._listeners: List[Callable] = []
        self._http_client: Optional[httpx.AsyncClient] = None

        # Metrics
        self._health_checks_count = 0
        self._discoveries_count = 0

    async def start(self):
        """Start discovery service."""
        if self._running:
            return

        self._running = True
        self._http_client = httpx.AsyncClient(timeout=self.config.health_check_timeout)

        # Start background tasks
        self._health_task = asyncio.create_task(self._health_check_loop())
        if self.config.broadcast_discovery:
            self._discovery_task = asyncio.create_task(self._broadcast_discovery_loop())
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

        # Subscribe to discovery messages
        self.bus.subscribe(
            subscriber_id="discovery_service",
            handler=self._handle_discovery_message,
            message_types=[MessageType.DISCOVERY],
        )

        logger.info("Discovery service started")

    async def stop(self):
        """Stop discovery service."""
        self._running = False

        for task in [self._health_task, self._discovery_task, self._cleanup_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        if self._http_client:
            await self._http_client.aclose()

        self.bus.unsubscribe("discovery_service")
        logger.info("Discovery service stopped")

    async def _health_check_loop(self):
        """Background health check loop."""
        while self._running:
            try:
                agents = self.card_manager.list_all()
                for agent in agents:
                    await self._check_agent_health(agent)
                await asyncio.sleep(self.config.health_check_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check loop error: {e}")
                await asyncio.sleep(5)

    async def _broadcast_discovery_loop(self):
        """Background discovery broadcast loop."""
        while self._running:
            try:
                await self._broadcast_discovery_request()
                await asyncio.sleep(self.config.broadcast_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Discovery broadcast error: {e}")
                await asyncio.sleep(5)

    async def _cleanup_loop(self):
        """Background cleanup loop."""
        while self._running:
            try:
                await self._cleanup_stale_agents()
                await asyncio.sleep(self.config.cleanup_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")
                await asyncio.sleep(5)

    async def _check_agent_health(self, agent: AgentCard) -> HealthCheckResult:
        """Check health of an agent.

        Args:
            agent: Agent to check

        Returns:
            HealthCheckResult
        """
        self._health_checks_count += 1
        start_time = time.time()

        result = HealthCheckResult(agent_id=agent.id, healthy=False)

        if not agent.primary_endpoint:
            result.error = "No endpoint configured"
            self._record_health_result(agent.id, result)
            return result

        try:
            response = await self._http_client.get(agent.primary_endpoint.health_url)
            latency = (time.time() - start_time) * 1000

            if response.status_code == 200:
                result.healthy = True
                result.latency_ms = latency
                self._record_success(agent.id)
            else:
                result.error = f"HTTP {response.status_code}"
                self._record_failure(agent.id)

        except httpx.TimeoutException:
            result.error = "Timeout"
            self._record_failure(agent.id)
        except httpx.RequestError as e:
            result.error = str(e)
            self._record_failure(agent.id)
        except Exception as e:
            result.error = str(e)
            self._record_failure(agent.id)

        self._record_health_result(agent.id, result)

        # Update agent status based on health
        await self._update_agent_status(agent.id)

        return result

    def _record_health_result(self, agent_id: str, result: HealthCheckResult):
        """Record health check result."""
        if agent_id not in self._health_status:
            self._health_status[agent_id] = []

        self._health_status[agent_id].append(result)
        # Keep only last 10 results
        if len(self._health_status[agent_id]) > 10:
            self._health_status[agent_id] = self._health_status[agent_id][-10:]

    def _record_success(self, agent_id: str):
        """Record successful health check."""
        self._success_counts[agent_id] = self._success_counts.get(agent_id, 0) + 1
        self._failure_counts[agent_id] = 0

    def _record_failure(self, agent_id: str):
        """Record failed health check."""
        self._failure_counts[agent_id] = self._failure_counts.get(agent_id, 0) + 1
        self._success_counts[agent_id] = 0

    async def _update_agent_status(self, agent_id: str):
        """Update agent status based on health checks.

        Args:
            agent_id: Agent ID
        """
        failures = self._failure_counts.get(agent_id, 0)
        successes = self._success_counts.get(agent_id, 0)

        agent = self.card_manager.get(agent_id)
        if not agent:
            return

        old_status = agent.status

        if failures >= self.config.unhealthy_threshold:
            new_status = AgentStatus.OFFLINE
        elif successes >= self.config.healthy_threshold:
            new_status = AgentStatus.ONLINE
        else:
            new_status = agent.status  # Keep current

        if old_status != new_status:
            self.card_manager.update_status(agent_id, new_status)
            await self._notify_listeners("status_changed", {
                "agent_id": agent_id,
                "old_status": old_status.value,
                "new_status": new_status.value,
            })

    async def _broadcast_discovery_request(self):
        """Broadcast discovery request to find new agents."""
        message = Message(
            type=MessageType.DISCOVERY,
            sender_id="discovery_service",
            subject="agent_discovery",
            body={
                "action": "discover",
                "timestamp": datetime.utcnow().isoformat(),
            },
        )
        await self.bus.broadcast(
            sender_id="discovery_service",
            body=message.body,
            subject="agent_discovery",
        )

    async def _cleanup_stale_agents(self):
        """Remove stale agents that haven't been seen."""
        now = datetime.utcnow()
        stale_timeout = timedelta(seconds=self.config.stale_agent_timeout)

        for agent in self.card_manager.list_all():
            if agent.last_seen_at:
                if now - agent.last_seen_at > stale_timeout:
                    logger.info(
                        "Removing stale agent",
                        agent_id=agent.id,
                        last_seen=agent.last_seen_at.isoformat(),
                    )
                    self.card_manager.unregister(agent.id)
                    await self._notify_listeners("agent_removed", {"agent_id": agent.id})

    async def _handle_discovery_message(self, message: Message):
        """Handle discovery message.

        Args:
            message: Discovery message
        """
        body = message.body
        action = body.get("action")

        if action == "discover":
            # Someone is discovering, respond with our info
            pass  # Handled by individual agents
        elif action == "announce":
            # Agent announcing itself
            agent_data = body.get("agent")
            if agent_data:
                agent = AgentCard.model_validate(agent_data)
                self.card_manager.register(agent)
                await self._notify_listeners("agent_discovered", {"agent": agent})

    async def discover(
        self,
        query: Optional[DiscoveryQuery] = None,
        use_cache: bool = True,
    ) -> DiscoveryResult:
        """Discover agents matching criteria.

        Args:
            query: Discovery query
            use_cache: Use cached results

        Returns:
            DiscoveryResult
        """
        self._discoveries_count += 1
        start_time = time.time()

        query = query or DiscoveryQuery(requester_id="anonymous")

        # Check cache
        cache_key = self._get_cache_key(query)
        if use_cache and cache_key in self._cache:
            cache_time = self._cache_times.get(cache_key)
            if cache_time and (datetime.utcnow() - cache_time).total_seconds() < self.config.cache_ttl:
                return self._cache[cache_key]

        # Search agents
        candidates = self.card_manager.list_all()
        results: List[AgentCard] = []

        for agent in candidates:
            if self._matches_query(agent, query):
                results.append(agent)

        # Sort by load (prefer less loaded agents)
        results.sort(key=lambda a: a.load)

        # Limit results
        results = results[:query.max_results]

        search_time = (time.time() - start_time) * 1000

        result = DiscoveryResult(
            query_id=query.id,
            agents=results,
            total_found=len(results),
            search_time_ms=search_time,
        )

        # Cache result
        self._cache[cache_key] = result
        self._cache_times[cache_key] = datetime.utcnow()

        return result

    def _matches_query(self, agent: AgentCard, query: DiscoveryQuery) -> bool:
        """Check if agent matches query.

        Args:
            agent: Agent to check
            query: Query criteria

        Returns:
            True if matches
        """
        # Status filter
        if query.status_filter and agent.status not in query.status_filter:
            return False

        # Trust level
        if agent.trust_level < query.min_trust_level:
            return False

        # Load filter
        if agent.load > query.max_load:
            return False

        # Capability filter
        if query.capability_names:
            if not any(agent.has_capability(c) for c in query.capability_names):
                return False

        # Capability type filter
        if query.capability_types:
            agent_cap_types = {c.type for c in agent.capabilities}
            if not any(t in agent_cap_types for t in query.capability_types):
                return False

        # Agent type filter
        if query.agent_types and agent.agent_type not in query.agent_types:
            return False

        # Role filter
        if query.roles and not any(r in agent.roles for r in query.roles):
            return False

        # Tag filter
        if query.tags and not any(t in agent.tags for t in query.tags):
            return False

        return True

    def _get_cache_key(self, query: DiscoveryQuery) -> str:
        """Get cache key for query."""
        parts = [
            ",".join(sorted(query.capability_names)),
            ",".join(sorted(t.value for t in query.capability_types)),
            ",".join(sorted(query.agent_types)),
            ",".join(sorted(query.roles)),
            ",".join(sorted(query.tags)),
            str(query.min_trust_level),
            str(query.max_load),
        ]
        return "|".join(parts)

    async def find_by_capability(
        self,
        capability_name: str,
        only_available: bool = True,
    ) -> List[AgentCard]:
        """Find agents with a capability.

        Args:
            capability_name: Capability name
            only_available: Only available agents

        Returns:
            List of agents
        """
        query = DiscoveryQuery(
            requester_id="system",
            capability_names=[capability_name],
            status_filter=[AgentStatus.ONLINE] if only_available else list(AgentStatus),
        )
        result = await self.discover(query)
        return result.agents

    async def find_best_for_task(
        self,
        required_capabilities: List[str],
        preferred_type: Optional[str] = None,
    ) -> Optional[AgentCard]:
        """Find best agent for a task.

        Args:
            required_capabilities: Required capabilities
            preferred_type: Preferred agent type

        Returns:
            Best matching agent or None
        """
        query = DiscoveryQuery(
            requester_id="system",
            capability_names=required_capabilities,
            agent_types=[preferred_type] if preferred_type else [],
            status_filter=[AgentStatus.ONLINE],
            max_results=10,
        )

        result = await self.discover(query)

        if not result.agents:
            return None

        # Score agents
        scored = []
        for agent in result.agents:
            score = 0.0

            # Capability match score
            matched = sum(1 for c in required_capabilities if agent.has_capability(c))
            score += (matched / len(required_capabilities)) * 50

            # Load score (prefer lower load)
            score += (1.0 - agent.load) * 30

            # Trust score
            score += agent.trust_level * 2

            scored.append((agent, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0] if scored else None

    def get_agent_health(self, agent_id: str) -> List[HealthCheckResult]:
        """Get health history for an agent.

        Args:
            agent_id: Agent ID

        Returns:
            List of health check results
        """
        return self._health_status.get(agent_id, [])

    def add_listener(self, callback: Callable):
        """Add event listener."""
        self._listeners.append(callback)

    async def _notify_listeners(self, event_type: str, data: Any):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(event_type, data)
                else:
                    listener(event_type, data)
            except Exception as e:
                logger.warning(f"Listener error: {e}")

    def get_metrics(self) -> Dict[str, Any]:
        """Get service metrics."""
        online = sum(1 for a in self.card_manager.list_all() if a.status == AgentStatus.ONLINE)
        total = len(self.card_manager.list_all())

        return {
            "health_checks": self._health_checks_count,
            "discoveries": self._discoveries_count,
            "total_agents": total,
            "online_agents": online,
            "offline_agents": total - online,
            "cache_size": len(self._cache),
        }


# Global discovery service
_default_service: Optional[AgentDiscoveryService] = None


def get_discovery_service(config: Optional[DiscoveryConfig] = None) -> AgentDiscoveryService:
    """Get the global discovery service.

    Args:
        config: Discovery configuration

    Returns:
        AgentDiscoveryService instance
    """
    global _default_service
    if _default_service is None:
        _default_service = AgentDiscoveryService(config)
    return _default_service


async def discover_agents(
    capability_names: Optional[List[str]] = None,
    agent_types: Optional[List[str]] = None,
    **kwargs,
) -> DiscoveryResult:
    """Discover agents.

    Args:
        capability_names: Required capabilities
        agent_types: Agent types
        **kwargs: Additional query parameters

    Returns:
        DiscoveryResult
    """
    service = get_discovery_service()
    query = DiscoveryQuery(
        requester_id="anonymous",
        capability_names=capability_names or [],
        agent_types=agent_types or [],
        **kwargs,
    )
    return await service.discover(query)


async def reset_discovery_service() -> None:
    """Reset the global discovery service for test isolation."""
    global _default_service
    if _default_service is not None:
        await _default_service.stop()
        _default_service = None
