"""Health monitoring and auto-recovery."""

import asyncio
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


class HealthStatus(str, Enum):
    """Health status levels."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class CheckResult(BaseModel):
    """Result of a health check."""

    name: str
    status: HealthStatus
    message: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: Optional[float] = None
    checked_at: datetime = Field(default_factory=datetime.utcnow)


class HealthCheckConfig(BaseModel):
    """Health check configuration."""

    name: str
    interval: float = Field(default=30.0, gt=0, description="Check interval in seconds")
    timeout: float = Field(default=10.0, gt=0, description="Check timeout in seconds")
    failure_threshold: int = Field(default=3, ge=1, description="Failures before unhealthy")
    success_threshold: int = Field(default=1, ge=1, description="Successes before healthy")
    enabled: bool = Field(default=True)


class HealthCheck:
    """Individual health check."""

    def __init__(
        self,
        config: HealthCheckConfig,
        check_func: Callable[[], bool],
    ):
        """Initialize health check.

        Args:
            config: Check configuration
            check_func: Function that returns True if healthy
        """
        self.config = config
        self._check_func = check_func
        self._status = HealthStatus.UNKNOWN
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_result: Optional[CheckResult] = None
        self._history: List[CheckResult] = []

    @property
    def status(self) -> HealthStatus:
        """Get current status."""
        return self._status

    @property
    def last_result(self) -> Optional[CheckResult]:
        """Get last check result."""
        return self._last_result

    async def check(self) -> CheckResult:
        """Perform health check.

        Returns:
            CheckResult
        """
        start_time = datetime.utcnow()
        result = CheckResult(name=self.config.name, status=HealthStatus.UNKNOWN)

        try:
            if asyncio.iscoroutinefunction(self._check_func):
                check_task = self._check_func()
            else:
                check_task = asyncio.to_thread(self._check_func)

            is_healthy = await asyncio.wait_for(
                check_task,
                timeout=self.config.timeout,
            )

            latency = (datetime.utcnow() - start_time).total_seconds() * 1000
            result.latency_ms = latency

            if is_healthy:
                self._consecutive_successes += 1
                self._consecutive_failures = 0

                if self._consecutive_successes >= self.config.success_threshold:
                    self._status = HealthStatus.HEALTHY
                    result.status = HealthStatus.HEALTHY
                else:
                    result.status = self._status  # Keep previous
            else:
                self._consecutive_failures += 1
                self._consecutive_successes = 0
                result.status = HealthStatus.DEGRADED
                result.message = "Check returned false"

        except asyncio.TimeoutError:
            self._consecutive_failures += 1
            self._consecutive_successes = 0
            result.status = HealthStatus.DEGRADED
            result.message = f"Check timed out after {self.config.timeout}s"

        except Exception as e:
            self._consecutive_failures += 1
            self._consecutive_successes = 0
            result.status = HealthStatus.DEGRADED
            result.message = str(e)

        # Update status based on failures
        if self._consecutive_failures >= self.config.failure_threshold:
            self._status = HealthStatus.UNHEALTHY
            result.status = HealthStatus.UNHEALTHY

        result.details = {
            "consecutive_failures": self._consecutive_failures,
            "consecutive_successes": self._consecutive_successes,
        }

        self._last_result = result
        self._history.append(result)
        if len(self._history) > 100:
            self._history = self._history[-100:]

        return result


class RecoveryAction(BaseModel):
    """Recovery action definition."""

    name: str
    description: str = ""
    action: str  # Function name or command
    conditions: Dict[str, Any] = Field(default_factory=dict)
    cooldown: float = Field(default=60.0, description="Cooldown between executions")
    max_attempts: int = Field(default=3, description="Max attempts before giving up")


class RecoveryManager:
    """Manage auto-recovery actions."""

    def __init__(self):
        """Initialize recovery manager."""
        self._actions: Dict[str, RecoveryAction] = {}
        self._action_funcs: Dict[str, Callable] = {}
        self._last_executed: Dict[str, datetime] = {}
        self._attempt_counts: Dict[str, int] = {}
        self._listeners: List[Callable] = []

    def register_action(
        self,
        action: RecoveryAction,
        func: Callable,
    ):
        """Register a recovery action.

        Args:
            action: Action definition
            func: Function to execute
        """
        self._actions[action.name] = action
        self._action_funcs[action.name] = func
        self._attempt_counts[action.name] = 0

    def add_listener(self, callback: Callable):
        """Add recovery event listener."""
        self._listeners.append(callback)

    async def _notify_listeners(self, event: str, data: Any = None):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(event, data)
                else:
                    listener(event, data)
            except Exception as e:
                logger.warning("Recovery listener error", error=str(e))

    def _can_execute(self, action_name: str) -> bool:
        """Check if action can be executed.

        Args:
            action_name: Action name

        Returns:
            True if can execute
        """
        action = self._actions.get(action_name)
        if not action:
            return False

        # Check cooldown
        last_exec = self._last_executed.get(action_name)
        if last_exec:
            elapsed = (datetime.utcnow() - last_exec).total_seconds()
            if elapsed < action.cooldown:
                return False

        # Check max attempts
        if self._attempt_counts.get(action_name, 0) >= action.max_attempts:
            return False

        return True

    async def execute_action(self, action_name: str, **kwargs) -> bool:
        """Execute a recovery action.

        Args:
            action_name: Action name
            **kwargs: Additional arguments

        Returns:
            True if successful
        """
        if not self._can_execute(action_name):
            logger.debug("Recovery action skipped", action=action_name)
            return False

        action = self._actions[action_name]
        func = self._action_funcs[action_name]

        self._attempt_counts[action_name] = self._attempt_counts.get(action_name, 0) + 1
        self._last_executed[action_name] = datetime.utcnow()

        logger.info(
            "Executing recovery action",
            action=action_name,
            attempt=self._attempt_counts[action_name],
        )

        await self._notify_listeners("action_started", {
            "action": action_name,
            "attempt": self._attempt_counts[action_name],
        })

        try:
            if asyncio.iscoroutinefunction(func):
                await func(**kwargs)
            else:
                func(**kwargs)

            # Reset attempt count on success
            self._attempt_counts[action_name] = 0

            await self._notify_listeners("action_completed", {
                "action": action_name,
                "success": True,
            })

            logger.info("Recovery action completed", action=action_name)
            return True

        except Exception as e:
            await self._notify_listeners("action_failed", {
                "action": action_name,
                "error": str(e),
            })

            logger.error(
                "Recovery action failed",
                action=action_name,
                error=str(e),
            )
            return False

    def reset_attempts(self, action_name: str):
        """Reset attempt count for action.

        Args:
            action_name: Action name
        """
        self._attempt_counts[action_name] = 0


class HealthMonitor:
    """Health monitoring system with auto-recovery."""

    def __init__(self, name: str = "default"):
        """Initialize health monitor.

        Args:
            name: Monitor name
        """
        self.name = name
        self._checks: Dict[str, HealthCheck] = {}
        self._recovery = RecoveryManager()
        self._overall_status = HealthStatus.UNKNOWN
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._listeners: List[Callable] = []
        self._status_history: List[Dict[str, Any]] = []

    def add_check(
        self,
        name: str,
        check_func: Callable[[], bool],
        interval: float = 30.0,
        timeout: float = 10.0,
        failure_threshold: int = 3,
        success_threshold: int = 1,
    ):
        """Add a health check.

        Args:
            name: Check name
            check_func: Check function
            interval: Check interval
            timeout: Check timeout
            failure_threshold: Failures before unhealthy
            success_threshold: Successes before healthy
        """
        config = HealthCheckConfig(
            name=name,
            interval=interval,
            timeout=timeout,
            failure_threshold=failure_threshold,
            success_threshold=success_threshold,
        )
        self._checks[name] = HealthCheck(config, check_func)

    def add_recovery_action(
        self,
        name: str,
        func: Callable,
        description: str = "",
        cooldown: float = 60.0,
        max_attempts: int = 3,
    ):
        """Add a recovery action.

        Args:
            name: Action name
            func: Action function
            description: Action description
            cooldown: Cooldown between executions
            max_attempts: Max attempts
        """
        action = RecoveryAction(
            name=name,
            description=description,
            action=name,
            cooldown=cooldown,
            max_attempts=max_attempts,
        )
        self._recovery.register_action(action, func)

    def add_listener(self, callback: Callable):
        """Add status change listener."""
        self._listeners.append(callback)

    async def _notify_listeners(self, old_status: HealthStatus, new_status: HealthStatus):
        """Notify listeners of status change."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(self, old_status, new_status)
                else:
                    listener(self, old_status, new_status)
            except Exception as e:
                logger.warning("Health listener error", error=str(e))

    async def start(self):
        """Start health monitoring."""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._monitor_loop())
        logger.info("Health monitor started", name=self.name)

    async def stop(self):
        """Stop health monitoring."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Health monitor stopped", name=self.name)

    async def _monitor_loop(self):
        """Main monitoring loop."""
        while self._running:
            await self._run_checks()
            await self._evaluate_status()

            # Sleep for minimum interval
            min_interval = min(
                c.config.interval for c in self._checks.values()
            ) if self._checks else 30.0
            await asyncio.sleep(min_interval)

    async def _run_checks(self):
        """Run all health checks."""
        tasks = []
        for check in self._checks.values():
            if check.config.enabled:
                tasks.append(check.check())

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _evaluate_status(self):
        """Evaluate overall status and trigger recovery if needed."""
        if not self._checks:
            self._overall_status = HealthStatus.UNKNOWN
            return

        statuses = [c.status for c in self._checks.values()]

        old_status = self._overall_status

        if all(s == HealthStatus.HEALTHY for s in statuses):
            self._overall_status = HealthStatus.HEALTHY
        elif any(s == HealthStatus.UNHEALTHY for s in statuses):
            self._overall_status = HealthStatus.UNHEALTHY
        elif any(s == HealthStatus.DEGRADED for s in statuses):
            self._overall_status = HealthStatus.DEGRADED
        else:
            self._overall_status = HealthStatus.UNKNOWN

        # Record history
        self._status_history.append({
            "status": self._overall_status,
            "timestamp": datetime.utcnow(),
            "checks": {name: c.status for name, c in self._checks.items()},
        })
        if len(self._status_history) > 1000:
            self._status_history = self._status_history[-1000:]

        # Notify if status changed
        if old_status != self._overall_status:
            logger.info(
                "Health status changed",
                name=self.name,
                old_status=old_status.value,
                new_status=self._overall_status.value,
            )
            await self._notify_listeners(old_status, self._overall_status)

    async def check_now(self) -> Dict[str, CheckResult]:
        """Run all checks immediately.

        Returns:
            Dict of check results
        """
        results = {}
        for name, check in self._checks.items():
            results[name] = await check.check()
        await self._evaluate_status()
        return results

    async def trigger_recovery(self, action_name: str, **kwargs) -> bool:
        """Manually trigger a recovery action.

        Args:
            action_name: Action name
            **kwargs: Additional arguments

        Returns:
            True if successful
        """
        return await self._recovery.execute_action(action_name, **kwargs)

    def get_status(self) -> Dict[str, Any]:
        """Get overall health status.

        Returns:
            Status dict
        """
        return {
            "name": self.name,
            "status": self._overall_status.value,
            "checks": {
                name: {
                    "status": check.status.value,
                    "last_result": check.last_result.model_dump() if check.last_result else None,
                }
                for name, check in self._checks.items()
            },
            "running": self._running,
        }

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get status history.

        Args:
            limit: Max entries

        Returns:
            Status history
        """
        return self._status_history[-limit:]


# Global health monitor
_default_monitor: Optional[HealthMonitor] = None


def get_health_monitor(name: str = "default") -> HealthMonitor:
    """Get or create health monitor.

    Args:
        name: Monitor name

    Returns:
        HealthMonitor instance
    """
    global _default_monitor
    if _default_monitor is None or _default_monitor.name != name:
        _default_monitor = HealthMonitor(name)
    return _default_monitor


def reset_default_monitor() -> None:
    """Reset the global default monitor for test isolation."""
    global _default_monitor
    _default_monitor = None
