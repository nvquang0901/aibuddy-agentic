"""Load Balancer - Request distribution across backends."""

import asyncio
import hashlib
import random
import time
from abc import ABC, abstractmethod
from collections import defaultdict, OrderedDict, deque
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, TypeVar

import httpx
import structlog

from resource_optimization.models import (
    LoadBalanceStrategy,
    BackendServer,
    LoadBalancerConfig,
    LoadBalancerStats,
)

logger = structlog.get_logger(__name__)

# Metrics imports (Task 2.1.1)
try:
    from app.metrics import sticky_session_evictions, sticky_session_expirations
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False

T = TypeVar("T")


class LoadBalanceAlgorithm(ABC):
    """Abstract load balancing algorithm."""

    @abstractmethod
    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        """Select a backend server.

        Args:
            backends: Available backends
            context: Request context

        Returns:
            Selected backend or None
        """
        pass


class RoundRobinAlgorithm(LoadBalanceAlgorithm):
    """Round-robin load balancing."""

    def __init__(self):
        self._index = 0

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        backend = healthy[self._index % len(healthy)]
        self._index += 1
        return backend


class WeightedRoundRobinAlgorithm(LoadBalanceAlgorithm):
    """Weighted round-robin load balancing."""

    def __init__(self):
        self._current_weights: Dict[str, int] = defaultdict(int)

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        # Calculate total weight
        total_weight = sum(b.weight for b in healthy)
        if total_weight == 0:
            return healthy[0]

        # Find backend with highest current weight
        max_weight = -1
        selected = None

        for backend in healthy:
            self._current_weights[backend.id] += backend.weight
            if self._current_weights[backend.id] > max_weight:
                max_weight = self._current_weights[backend.id]
                selected = backend

        if selected:
            self._current_weights[selected.id] -= total_weight

        return selected


class LeastConnectionsAlgorithm(LoadBalanceAlgorithm):
    """Least connections load balancing."""

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        # Select backend with fewest connections
        return min(healthy, key=lambda b: b.current_connections)


class LeastResponseTimeAlgorithm(LoadBalanceAlgorithm):
    """Least response time load balancing."""

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        # Select backend with lowest average response time
        # If no response time data, use round-robin
        backends_with_data = [b for b in healthy if b.avg_response_time_ms > 0]
        if not backends_with_data:
            return healthy[0]

        return min(backends_with_data, key=lambda b: b.avg_response_time_ms)


class IPHashAlgorithm(LoadBalanceAlgorithm):
    """IP hash load balancing for sticky sessions."""

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        # Get client IP from context
        client_ip = context.get("client_ip", "") if context else ""
        if not client_ip:
            return healthy[0]

        # Hash IP to select backend
        hash_value = int(hashlib.md5(client_ip.encode()).hexdigest(), 16)
        index = hash_value % len(healthy)
        return healthy[index]


class RandomAlgorithm(LoadBalanceAlgorithm):
    """Random load balancing."""

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        return random.choice(healthy)


class WeightedRandomAlgorithm(LoadBalanceAlgorithm):
    """Weighted random load balancing."""

    def select(self, backends: List[BackendServer], context: Optional[Dict] = None) -> Optional[BackendServer]:
        if not backends:
            return None

        healthy = [b for b in backends if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        total_weight = sum(b.weight for b in healthy)
        if total_weight == 0:
            return random.choice(healthy)

        r = random.uniform(0, total_weight)
        cumulative = 0
        for backend in healthy:
            cumulative += backend.weight
            if r <= cumulative:
                return backend

        return healthy[-1]


class LoadBalancer:
    """Load balancer for distributing requests across backends."""

    # Configuration constants (Task 2.1.1, 2.1.2, 2.1.3)
    DEFAULT_MAX_STICKY_SESSIONS = 100_000
    DEFAULT_RESPONSE_HISTORY_SIZE = 1000
    DEFAULT_STICKY_SESSION_TTL = 3600  # 1 hour
    DEFAULT_CLEANUP_INTERVAL = 60  # 1 minute

    def __init__(self, config: Optional[LoadBalancerConfig] = None):
        """Initialize load balancer.

        Args:
            config: Load balancer configuration
        """
        self.config = config or LoadBalancerConfig()

        self._backends: Dict[str, BackendServer] = {}
        self._algorithm = self._create_algorithm(self.config.strategy)

        # Bounded sticky sessions with LRU eviction (Task 2.1.1)
        self._max_sticky_sessions = getattr(
            self.config, 'max_sticky_sessions', self.DEFAULT_MAX_STICKY_SESSIONS
        )
        self._sticky_sessions: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._sticky_session_ttl = getattr(
            self.config, 'sticky_session_ttl_seconds', self.DEFAULT_STICKY_SESSION_TTL
        )

        # Health check state
        self._health_check_task: Optional[asyncio.Task] = None
        self._cleanup_task: Optional[asyncio.Task] = None
        self._failure_counts: Dict[str, int] = defaultdict(int)
        self._success_counts: Dict[str, int] = defaultdict(int)

        # Stats
        self._stats = LoadBalancerStats()
        # Bounded response time history using deque (Task 2.1.2)
        self._response_history_size = getattr(
            self.config, 'response_history_size', self.DEFAULT_RESPONSE_HISTORY_SIZE
        )
        self._response_times: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._response_history_size)
        )

        # HTTP client
        self._client: Optional[httpx.AsyncClient] = None

    def _create_algorithm(self, strategy: LoadBalanceStrategy) -> LoadBalanceAlgorithm:
        """Create load balancing algorithm.

        Args:
            strategy: Load balance strategy

        Returns:
            Algorithm instance
        """
        algorithms = {
            LoadBalanceStrategy.ROUND_ROBIN: RoundRobinAlgorithm,
            LoadBalanceStrategy.WEIGHTED_ROUND_ROBIN: WeightedRoundRobinAlgorithm,
            LoadBalanceStrategy.LEAST_CONNECTIONS: LeastConnectionsAlgorithm,
            LoadBalanceStrategy.LEAST_RESPONSE_TIME: LeastResponseTimeAlgorithm,
            LoadBalanceStrategy.IP_HASH: IPHashAlgorithm,
            LoadBalanceStrategy.RANDOM: RandomAlgorithm,
            LoadBalanceStrategy.WEIGHTED_RANDOM: WeightedRandomAlgorithm,
        }
        return algorithms.get(strategy, RoundRobinAlgorithm)()

    async def start(self):
        """Start load balancer."""
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=self.config.connection_timeout_seconds,
                read=self.config.request_timeout_seconds,
                write=self.config.request_timeout_seconds,
                pool=5.0,
            )
        )

        if self.config.health_check_enabled:
            self._health_check_task = asyncio.create_task(self._health_check_loop())

        # Start sticky session cleanup task (Task 2.1.3)
        self._cleanup_task = asyncio.create_task(self._cleanup_expired_sessions())

        logger.info(
            "Load balancer started",
            strategy=self.config.strategy.value,
            backends=len(self._backends),
            max_sticky_sessions=self._max_sticky_sessions,
        )

    async def stop(self):
        """Stop load balancer."""
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass

        # Stop cleanup task (Task 2.1.3)
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        if self._client:
            await self._client.aclose()

        logger.info("Load balancer stopped")

    def add_backend(
        self,
        host: str,
        port: int,
        weight: int = 1,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BackendServer:
        """Add a backend server.

        Args:
            host: Server host
            port: Server port
            weight: Server weight
            metadata: Additional metadata

        Returns:
            BackendServer
        """
        backend = BackendServer(
            host=host,
            port=port,
            weight=weight,
            metadata=metadata or {},
        )
        self._backends[backend.id] = backend
        self._stats.total_backends += 1
        self._stats.healthy_backends += 1

        logger.info(f"Backend added: {backend.url}", weight=weight)
        return backend

    def remove_backend(self, backend_id: str):
        """Remove a backend server.

        Args:
            backend_id: Backend ID
        """
        backend = self._backends.pop(backend_id, None)
        if backend:
            self._stats.total_backends -= 1
            if backend.is_healthy:
                self._stats.healthy_backends -= 1
            logger.info(f"Backend removed: {backend.url}")

    def enable_backend(self, backend_id: str):
        """Enable a backend.

        Args:
            backend_id: Backend ID
        """
        if backend_id in self._backends:
            self._backends[backend_id].is_enabled = True

    def disable_backend(self, backend_id: str):
        """Disable a backend.

        Args:
            backend_id: Backend ID
        """
        if backend_id in self._backends:
            self._backends[backend_id].is_enabled = False

    def get_backend(self, backend_id: str) -> Optional[BackendServer]:
        """Get a backend by ID.

        Args:
            backend_id: Backend ID

        Returns:
            BackendServer or None
        """
        return self._backends.get(backend_id)

    def get_backends(self) -> List[BackendServer]:
        """Get all backends.

        Returns:
            List of backends
        """
        return list(self._backends.values())

    def _set_sticky_session(self, session_id: str, backend_id: str):
        """Set sticky session with LRU eviction (Task 2.1.1).

        Args:
            session_id: Session ID
            backend_id: Backend ID
        """
        # Check if we need to evict oldest entry
        if len(self._sticky_sessions) >= self._max_sticky_sessions:
            # Remove oldest (first) entry - LRU eviction
            evicted_session, _ = self._sticky_sessions.popitem(last=False)
            if METRICS_AVAILABLE:
                sticky_session_evictions.inc()
            logger.debug("sticky_session_evicted", session_id=evicted_session)

        # Add/update session (moves to end if exists)
        self._sticky_sessions[session_id] = {
            "backend_id": backend_id,
            "created_at": time.time()
        }
        # Move to end to mark as recently used
        self._sticky_sessions.move_to_end(session_id)

    def select_backend(
        self,
        context: Optional[Dict] = None,
        session_id: Optional[str] = None,
    ) -> Optional[BackendServer]:
        """Select a backend for a request.

        Args:
            context: Request context
            session_id: Session ID for sticky sessions

        Returns:
            Selected backend or None
        """
        backends = list(self._backends.values())

        # Check sticky session (Task 2.1.1 - using new structure)
        if self.config.sticky_sessions and session_id:
            session_data = self._sticky_sessions.get(session_id)
            if session_data:
                created_at = session_data.get("created_at", 0)
                # Check if not expired
                if time.time() - created_at < self._sticky_session_ttl:
                    backend = self._backends.get(session_data["backend_id"])
                    if backend and backend.is_healthy and backend.is_enabled:
                        # Move to end to mark as recently used
                        self._sticky_sessions.move_to_end(session_id)
                        return backend

                # Clear expired sticky session
                del self._sticky_sessions[session_id]
                if METRICS_AVAILABLE:
                    sticky_session_expirations.inc()

        # Select using algorithm
        backend = self._algorithm.select(backends, context)

        # Set sticky session with LRU eviction (Task 2.1.1)
        if backend and self.config.sticky_sessions and session_id:
            self._set_sticky_session(session_id, backend.id)

        return backend

    async def _cleanup_expired_sessions(self):
        """Background task to cleanup expired sticky sessions (Task 2.1.3)."""
        while True:
            try:
                await asyncio.sleep(self.DEFAULT_CLEANUP_INTERVAL)

                now = time.time()
                expired = []

                for session_id, data in self._sticky_sessions.items():
                    if now - data.get("created_at", 0) > self._sticky_session_ttl:
                        expired.append(session_id)

                for session_id in expired:
                    del self._sticky_sessions[session_id]
                    if METRICS_AVAILABLE:
                        sticky_session_expirations.inc()

                if expired:
                    logger.info("sticky_sessions_expired", count=len(expired))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("sticky_session_cleanup_error", error=str(e))

    async def forward_request(
        self,
        method: str,
        path: str,
        context: Optional[Dict] = None,
        session_id: Optional[str] = None,
        **kwargs,
    ) -> Optional[httpx.Response]:
        """Forward a request to a backend.

        Args:
            method: HTTP method
            path: Request path
            context: Request context
            session_id: Session ID
            **kwargs: Additional request arguments

        Returns:
            Response or None
        """
        backend = self.select_backend(context, session_id)
        if not backend:
            logger.error("No backend available")
            self._stats.failed_requests += 1
            return None

        url = f"{backend.url}{path}"
        start_time = time.perf_counter()

        try:
            backend.current_connections += 1
            self._stats.total_requests += 1

            response = await self._client.request(method, url, **kwargs)

            # Record success
            duration_ms = (time.perf_counter() - start_time) * 1000
            self._record_success(backend, duration_ms)

            return response

        except Exception as e:
            logger.error(f"Request to {url} failed: {e}")
            self._record_failure(backend)
            return None

        finally:
            backend.current_connections -= 1

    def _record_success(self, backend: BackendServer, duration_ms: float):
        """Record successful request.

        Args:
            backend: Backend server
            duration_ms: Request duration
        """
        backend.total_requests += 1
        self._stats.successful_requests += 1

        # Update response times using bounded deque (Task 2.1.2)
        # Deque automatically evicts oldest entries when maxlen is reached
        self._response_times[backend.id].append(duration_ms)

        # Calculate average from deque
        times = self._response_times[backend.id]
        backend.avg_response_time_ms = sum(times) / len(times) if times else 0

        # Update stats
        self._stats.by_backend[backend.id] = self._stats.by_backend.get(backend.id, 0) + 1

        # Reset failure count
        self._failure_counts[backend.id] = 0
        self._success_counts[backend.id] += 1

        # Mark healthy if enough successes
        if not backend.is_healthy:
            if self._success_counts[backend.id] >= self.config.min_successes_before_healthy:
                backend.is_healthy = True
                self._stats.healthy_backends += 1
                logger.info(f"Backend healthy: {backend.url}")

    def _record_failure(self, backend: BackendServer):
        """Record failed request.

        Args:
            backend: Backend server
        """
        backend.total_failures += 1
        self._stats.failed_requests += 1

        self._failure_counts[backend.id] += 1
        self._success_counts[backend.id] = 0

        # Mark unhealthy if too many failures
        if backend.is_healthy:
            if self._failure_counts[backend.id] >= self.config.max_failures_before_unhealthy:
                backend.is_healthy = False
                self._stats.healthy_backends -= 1
                logger.warning(f"Backend unhealthy: {backend.url}")

    async def _health_check_loop(self):
        """Periodic health check loop."""
        while True:
            try:
                await asyncio.sleep(self.config.health_check_interval_seconds)
                await self._run_health_checks()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check error: {e}")

    async def _run_health_checks(self):
        """Run health checks on all backends."""
        for backend in self._backends.values():
            try:
                url = f"{backend.url}{self.config.health_check_path}"
                response = await self._client.get(
                    url,
                    timeout=self.config.health_check_timeout_seconds,
                )

                backend.last_health_check = datetime.utcnow()

                if response.status_code == 200:
                    self._success_counts[backend.id] += 1
                    self._failure_counts[backend.id] = 0

                    if not backend.is_healthy:
                        if self._success_counts[backend.id] >= self.config.min_successes_before_healthy:
                            backend.is_healthy = True
                            self._stats.healthy_backends += 1
                            logger.info(f"Backend recovered: {backend.url}")
                else:
                    self._failure_counts[backend.id] += 1
                    self._success_counts[backend.id] = 0

                    if backend.is_healthy:
                        if self._failure_counts[backend.id] >= self.config.max_failures_before_unhealthy:
                            backend.is_healthy = False
                            self._stats.healthy_backends -= 1
                            logger.warning(f"Backend failed health check: {backend.url}")

            except Exception as e:
                logger.debug(f"Health check failed for {backend.url}: {e}")
                self._failure_counts[backend.id] += 1
                self._success_counts[backend.id] = 0

                if backend.is_healthy:
                    if self._failure_counts[backend.id] >= self.config.max_failures_before_unhealthy:
                        backend.is_healthy = False
                        self._stats.healthy_backends -= 1
                        logger.warning(f"Backend unreachable: {backend.url}")

    def get_stats(self) -> LoadBalancerStats:
        """Get load balancer statistics.

        Returns:
            LoadBalancerStats
        """
        self._stats.total_backends = len(self._backends)
        self._stats.healthy_backends = sum(
            1 for b in self._backends.values() if b.is_healthy
        )

        # Calculate average response time
        all_times = []
        for times in self._response_times.values():
            all_times.extend(times)
        if all_times:
            self._stats.avg_response_time_ms = sum(all_times) / len(all_times)

        return self._stats


class ServiceDiscovery:
    """Simple service discovery for load balancing."""

    def __init__(self, load_balancer: LoadBalancer):
        """Initialize service discovery.

        Args:
            load_balancer: Load balancer instance
        """
        self._lb = load_balancer
        self._services: Dict[str, List[BackendServer]] = defaultdict(list)

    def register_service(
        self,
        service_name: str,
        host: str,
        port: int,
        weight: int = 1,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BackendServer:
        """Register a service instance.

        Args:
            service_name: Service name
            host: Service host
            port: Service port
            weight: Instance weight
            metadata: Additional metadata

        Returns:
            BackendServer
        """
        metadata = metadata or {}
        metadata["service_name"] = service_name

        backend = self._lb.add_backend(host, port, weight, metadata)
        self._services[service_name].append(backend)

        logger.info(f"Service registered: {service_name} at {host}:{port}")
        return backend

    def deregister_service(self, service_name: str, backend_id: str):
        """Deregister a service instance.

        Args:
            service_name: Service name
            backend_id: Backend ID
        """
        if service_name in self._services:
            self._services[service_name] = [
                b for b in self._services[service_name] if b.id != backend_id
            ]
        self._lb.remove_backend(backend_id)

    def get_service_instances(self, service_name: str) -> List[BackendServer]:
        """Get instances of a service.

        Args:
            service_name: Service name

        Returns:
            List of backends
        """
        return self._services.get(service_name, [])

    def select_service_instance(
        self,
        service_name: str,
        context: Optional[Dict] = None,
    ) -> Optional[BackendServer]:
        """Select an instance of a service.

        Args:
            service_name: Service name
            context: Request context

        Returns:
            Selected backend or None
        """
        instances = self.get_service_instances(service_name)
        if not instances:
            return None

        healthy = [b for b in instances if b.is_healthy and b.is_enabled]
        if not healthy:
            return None

        return self._lb._algorithm.select(healthy, context)


# Global load balancer
_default_lb: Optional[LoadBalancer] = None


def get_load_balancer() -> LoadBalancer:
    """Get the global load balancer.

    Returns:
        LoadBalancer instance
    """
    global _default_lb
    if _default_lb is None:
        _default_lb = LoadBalancer()
    return _default_lb


def reset_load_balancer() -> None:
    """Reset the global load balancer for test isolation."""
    global _default_lb
    _default_lb = None
