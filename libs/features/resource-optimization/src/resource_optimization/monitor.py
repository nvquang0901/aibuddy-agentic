"""Resource Monitor - CPU, Memory, Disk monitoring."""

import asyncio
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import psutil
import structlog

from resource_optimization.models import (
    ResourceType,
    ResourceStatus,
    ResourceSnapshot,
    ResourceThreshold,
    ResourceAlert,
)

logger = structlog.get_logger(__name__)


class ResourceMonitor:
    """Monitors system resources (CPU, Memory, Disk, Network)."""

    def __init__(
        self,
        sampling_interval_seconds: float = 5.0,
        history_size: int = 1000,
        thresholds: Optional[Dict[ResourceType, ResourceThreshold]] = None,
    ):
        """Initialize resource monitor.

        Args:
            sampling_interval_seconds: Interval between samples
            history_size: Number of historical samples to keep
            thresholds: Resource thresholds for alerts
        """
        self.sampling_interval = sampling_interval_seconds
        self.history_size = history_size

        # Default thresholds
        self._thresholds = thresholds or {
            ResourceType.CPU: ResourceThreshold(
                resource_type=ResourceType.CPU,
                warning_threshold=70.0,
                critical_threshold=90.0,
            ),
            ResourceType.MEMORY: ResourceThreshold(
                resource_type=ResourceType.MEMORY,
                warning_threshold=75.0,
                critical_threshold=90.0,
            ),
            ResourceType.DISK: ResourceThreshold(
                resource_type=ResourceType.DISK,
                warning_threshold=80.0,
                critical_threshold=95.0,
            ),
        }

        # Historical data
        self._history: deque = deque(maxlen=history_size)
        self._alerts: List[ResourceAlert] = []
        self._active_alerts: Dict[ResourceType, ResourceAlert] = {}

        # Listeners
        self._alert_listeners: List[Callable] = []
        self._snapshot_listeners: List[Callable] = []

        # State
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None

        # Disk I/O tracking
        self._last_disk_io: Optional[Any] = None
        self._last_disk_io_time: Optional[datetime] = None

        # Network I/O tracking
        self._last_net_io: Optional[Any] = None
        self._last_net_io_time: Optional[datetime] = None

    async def start(self):
        """Start monitoring."""
        if self._running:
            return

        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info("Resource monitor started", interval=self.sampling_interval)

    async def stop(self):
        """Stop monitoring."""
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        logger.info("Resource monitor stopped")

    async def _monitor_loop(self):
        """Main monitoring loop."""
        while self._running:
            try:
                snapshot = await self.collect_snapshot()
                self._history.append(snapshot)

                # Check thresholds and generate alerts
                await self._check_thresholds(snapshot)

                # Notify listeners
                await self._notify_snapshot_listeners(snapshot)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Monitor error: {e}")

            await asyncio.sleep(self.sampling_interval)

    async def collect_snapshot(self) -> ResourceSnapshot:
        """Collect current resource snapshot.

        Returns:
            ResourceSnapshot with current values
        """
        now = datetime.utcnow()

        # CPU
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_count = psutil.cpu_count()
        cpu_freq = psutil.cpu_freq()
        cpu_freq_mhz = cpu_freq.current if cpu_freq else None

        # Memory
        memory = psutil.virtual_memory()
        memory_total_mb = memory.total / (1024 * 1024)
        memory_used_mb = memory.used / (1024 * 1024)
        memory_available_mb = memory.available / (1024 * 1024)
        memory_percent = memory.percent

        # Disk
        disk = psutil.disk_usage("/")
        disk_total_gb = disk.total / (1024 * 1024 * 1024)
        disk_used_gb = disk.used / (1024 * 1024 * 1024)
        disk_percent = disk.percent

        # Disk I/O rates
        disk_read_mb_s = 0.0
        disk_write_mb_s = 0.0
        try:
            disk_io = psutil.disk_io_counters()
            if disk_io and self._last_disk_io and self._last_disk_io_time:
                elapsed = (now - self._last_disk_io_time).total_seconds()
                if elapsed > 0:
                    disk_read_mb_s = (
                        disk_io.read_bytes - self._last_disk_io.read_bytes
                    ) / (1024 * 1024 * elapsed)
                    disk_write_mb_s = (
                        disk_io.write_bytes - self._last_disk_io.write_bytes
                    ) / (1024 * 1024 * elapsed)
            self._last_disk_io = disk_io
            self._last_disk_io_time = now
        except Exception:
            pass

        # Network I/O rates
        network_sent_mb_s = 0.0
        network_recv_mb_s = 0.0
        network_connections = 0
        try:
            net_io = psutil.net_io_counters()
            if net_io and self._last_net_io and self._last_net_io_time:
                elapsed = (now - self._last_net_io_time).total_seconds()
                if elapsed > 0:
                    network_sent_mb_s = (
                        net_io.bytes_sent - self._last_net_io.bytes_sent
                    ) / (1024 * 1024 * elapsed)
                    network_recv_mb_s = (
                        net_io.bytes_recv - self._last_net_io.bytes_recv
                    ) / (1024 * 1024 * elapsed)
            self._last_net_io = net_io
            self._last_net_io_time = now

            network_connections = len(psutil.net_connections())
        except Exception:
            pass

        # Process info
        process_count = len(psutil.pids())
        thread_count = sum(p.num_threads() for p in psutil.process_iter(["num_threads"]) if p.info.get("num_threads"))

        return ResourceSnapshot(
            timestamp=now,
            cpu_percent=cpu_percent,
            cpu_count=cpu_count,
            cpu_freq_mhz=cpu_freq_mhz,
            memory_total_mb=memory_total_mb,
            memory_used_mb=memory_used_mb,
            memory_percent=memory_percent,
            memory_available_mb=memory_available_mb,
            disk_total_gb=disk_total_gb,
            disk_used_gb=disk_used_gb,
            disk_percent=disk_percent,
            disk_read_mb_s=disk_read_mb_s,
            disk_write_mb_s=disk_write_mb_s,
            network_sent_mb_s=network_sent_mb_s,
            network_recv_mb_s=network_recv_mb_s,
            network_connections=network_connections,
            process_count=process_count,
            thread_count=thread_count,
        )

    async def _check_thresholds(self, snapshot: ResourceSnapshot):
        """Check thresholds and generate alerts."""
        checks = [
            (ResourceType.CPU, snapshot.cpu_percent),
            (ResourceType.MEMORY, snapshot.memory_percent),
            (ResourceType.DISK, snapshot.disk_percent),
        ]

        for resource_type, value in checks:
            threshold = self._thresholds.get(resource_type)
            if not threshold:
                continue

            status = threshold.get_status(value)

            # Check if status changed
            current_alert = self._active_alerts.get(resource_type)

            if status in [ResourceStatus.WARNING, ResourceStatus.CRITICAL]:
                if not current_alert or current_alert.status != status:
                    # Create new alert
                    alert = ResourceAlert(
                        resource_type=resource_type,
                        status=status,
                        current_value=value,
                        threshold_value=(
                            threshold.critical_threshold
                            if status == ResourceStatus.CRITICAL
                            else threshold.warning_threshold
                        ),
                        message=f"{resource_type.value.upper()} usage is {status.value}: {value:.1f}%",
                    )
                    self._alerts.append(alert)
                    self._active_alerts[resource_type] = alert
                    await self._notify_alert_listeners(alert)
                    logger.warning(
                        f"Resource alert: {alert.message}",
                        resource=resource_type.value,
                        status=status.value,
                        value=value,
                    )

            elif status == ResourceStatus.HEALTHY and current_alert:
                # Clear alert
                del self._active_alerts[resource_type]
                logger.info(
                    f"Resource recovered: {resource_type.value}",
                    value=value,
                )

    def set_threshold(self, threshold: ResourceThreshold):
        """Set threshold for a resource type.

        Args:
            threshold: Threshold configuration
        """
        self._thresholds[threshold.resource_type] = threshold

    def get_threshold(self, resource_type: ResourceType) -> Optional[ResourceThreshold]:
        """Get threshold for a resource type.

        Args:
            resource_type: Resource type

        Returns:
            Threshold or None
        """
        return self._thresholds.get(resource_type)

    def get_latest_snapshot(self) -> Optional[ResourceSnapshot]:
        """Get the latest snapshot.

        Returns:
            Latest snapshot or None
        """
        return self._history[-1] if self._history else None

    def get_history(
        self,
        minutes: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> List[ResourceSnapshot]:
        """Get historical snapshots.

        Args:
            minutes: Filter to last N minutes
            limit: Maximum number of snapshots

        Returns:
            List of snapshots
        """
        snapshots = list(self._history)

        if minutes:
            cutoff = datetime.utcnow() - timedelta(minutes=minutes)
            snapshots = [s for s in snapshots if s.timestamp >= cutoff]

        if limit:
            snapshots = snapshots[-limit:]

        return snapshots

    def get_alerts(
        self,
        resource_type: Optional[ResourceType] = None,
        status: Optional[ResourceStatus] = None,
        unacknowledged_only: bool = False,
    ) -> List[ResourceAlert]:
        """Get alerts.

        Args:
            resource_type: Filter by resource type
            status: Filter by status
            unacknowledged_only: Only unacknowledged alerts

        Returns:
            List of alerts
        """
        alerts = self._alerts

        if resource_type:
            alerts = [a for a in alerts if a.resource_type == resource_type]

        if status:
            alerts = [a for a in alerts if a.status == status]

        if unacknowledged_only:
            alerts = [a for a in alerts if not a.acknowledged]

        return alerts

    def get_active_alerts(self) -> List[ResourceAlert]:
        """Get currently active alerts.

        Returns:
            List of active alerts
        """
        return list(self._active_alerts.values())

    def acknowledge_alert(self, alert_id: str, acknowledged_by: Optional[str] = None):
        """Acknowledge an alert.

        Args:
            alert_id: Alert ID
            acknowledged_by: User who acknowledged
        """
        for alert in self._alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                alert.acknowledged_at = datetime.utcnow()
                alert.acknowledged_by = acknowledged_by
                logger.info(f"Alert acknowledged: {alert_id}", by=acknowledged_by)
                break

    def get_status(self) -> Dict[ResourceType, ResourceStatus]:
        """Get current status for all resources.

        Returns:
            Dict of resource type to status
        """
        snapshot = self.get_latest_snapshot()
        if not snapshot:
            return {rt: ResourceStatus.UNKNOWN for rt in ResourceType}

        result = {}
        for resource_type, threshold in self._thresholds.items():
            if resource_type == ResourceType.CPU:
                value = snapshot.cpu_percent
            elif resource_type == ResourceType.MEMORY:
                value = snapshot.memory_percent
            elif resource_type == ResourceType.DISK:
                value = snapshot.disk_percent
            else:
                result[resource_type] = ResourceStatus.UNKNOWN
                continue

            result[resource_type] = threshold.get_status(value)

        return result

    def get_averages(self, minutes: int = 5) -> Dict[str, float]:
        """Get average values over a time period.

        Args:
            minutes: Time period in minutes

        Returns:
            Dict of averages
        """
        snapshots = self.get_history(minutes=minutes)
        if not snapshots:
            return {}

        n = len(snapshots)
        return {
            "cpu_percent": sum(s.cpu_percent for s in snapshots) / n,
            "memory_percent": sum(s.memory_percent for s in snapshots) / n,
            "disk_percent": sum(s.disk_percent for s in snapshots) / n,
            "disk_read_mb_s": sum(s.disk_read_mb_s for s in snapshots) / n,
            "disk_write_mb_s": sum(s.disk_write_mb_s for s in snapshots) / n,
            "network_sent_mb_s": sum(s.network_sent_mb_s for s in snapshots) / n,
            "network_recv_mb_s": sum(s.network_recv_mb_s for s in snapshots) / n,
        }

    def on_alert(self, callback: Callable):
        """Register alert listener.

        Args:
            callback: Callback function(alert)
        """
        self._alert_listeners.append(callback)

    def on_snapshot(self, callback: Callable):
        """Register snapshot listener.

        Args:
            callback: Callback function(snapshot)
        """
        self._snapshot_listeners.append(callback)

    async def _notify_alert_listeners(self, alert: ResourceAlert):
        """Notify alert listeners."""
        for listener in self._alert_listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(alert)
                else:
                    listener(alert)
            except Exception as e:
                logger.error(f"Alert listener error: {e}")

    async def _notify_snapshot_listeners(self, snapshot: ResourceSnapshot):
        """Notify snapshot listeners."""
        for listener in self._snapshot_listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(snapshot)
                else:
                    listener(snapshot)
            except Exception as e:
                logger.error(f"Snapshot listener error: {e}")


class ProcessMonitor:
    """Monitors specific processes."""

    def __init__(self, pids: Optional[List[int]] = None):
        """Initialize process monitor.

        Args:
            pids: List of PIDs to monitor (None = current process)
        """
        self.pids = pids or [psutil.Process().pid]
        self._processes: Dict[int, psutil.Process] = {}
        self._refresh_processes()

    def _refresh_processes(self):
        """Refresh process handles."""
        self._processes = {}
        for pid in self.pids:
            try:
                self._processes[pid] = psutil.Process(pid)
            except psutil.NoSuchProcess:
                logger.warning(f"Process not found: {pid}")

    def get_process_info(self, pid: int) -> Optional[Dict[str, Any]]:
        """Get info for a specific process.

        Args:
            pid: Process ID

        Returns:
            Process info dict or None
        """
        process = self._processes.get(pid)
        if not process:
            return None

        try:
            with process.oneshot():
                return {
                    "pid": pid,
                    "name": process.name(),
                    "status": process.status(),
                    "cpu_percent": process.cpu_percent(),
                    "memory_percent": process.memory_percent(),
                    "memory_rss_mb": process.memory_info().rss / (1024 * 1024),
                    "num_threads": process.num_threads(),
                    "num_fds": process.num_fds() if hasattr(process, "num_fds") else None,
                    "create_time": datetime.fromtimestamp(process.create_time()),
                }
        except psutil.NoSuchProcess:
            self._refresh_processes()
            return None

    def get_all_process_info(self) -> List[Dict[str, Any]]:
        """Get info for all monitored processes.

        Returns:
            List of process info dicts
        """
        result = []
        for pid in self.pids:
            info = self.get_process_info(pid)
            if info:
                result.append(info)
        return result

    def add_pid(self, pid: int):
        """Add a PID to monitor.

        Args:
            pid: Process ID
        """
        if pid not in self.pids:
            self.pids.append(pid)
            self._refresh_processes()

    def remove_pid(self, pid: int):
        """Remove a PID from monitoring.

        Args:
            pid: Process ID
        """
        if pid in self.pids:
            self.pids.remove(pid)
            self._processes.pop(pid, None)


# Global monitor instance
_default_monitor: Optional[ResourceMonitor] = None


def get_resource_monitor() -> ResourceMonitor:
    """Get the global resource monitor.

    Returns:
        ResourceMonitor instance
    """
    global _default_monitor
    if _default_monitor is None:
        _default_monitor = ResourceMonitor()
    return _default_monitor


async def get_current_snapshot() -> ResourceSnapshot:
    """Get current resource snapshot.

    Returns:
        Current snapshot
    """
    monitor = get_resource_monitor()
    return await monitor.collect_snapshot()


def get_resource_status() -> Dict[ResourceType, ResourceStatus]:
    """Get current resource status.

    Returns:
        Status dict
    """
    monitor = get_resource_monitor()
    return monitor.get_status()


def reset_resource_monitor() -> None:
    """Reset the global resource monitor for test isolation."""
    global _default_monitor
    _default_monitor = None
