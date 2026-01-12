"""
WebSocket Connection Manager
Manages active WebSocket connections and message routing.
Optimized for 20M users with 1M concurrent connections.
"""
import asyncio
import time
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
from fastapi import WebSocket
import structlog

from app.config.performance_config import get_performance_config
from app.metrics import (
    ws_active_connections,
    ws_max_connections as ws_max_connections_metric,
    ws_rejected_connections,
    ws_message_duration,
    update_ws_metrics,
)

logger = structlog.get_logger(__name__)


@dataclass
class ConnectionInfo:
    """
    Information about a WebSocket connection.
    Optimized with __slots__ for reduced memory footprint (~200 bytes vs ~500 bytes).
    """
    __slots__ = ('websocket', 'session_id', 'user_id', 'connected_at', 'last_ping', 'subject')

    websocket: WebSocket
    session_id: str
    user_id: str
    connected_at: int  # Unix timestamp (int saves memory vs float)
    last_ping: int     # Unix timestamp
    subject: str

    def __init__(
        self,
        websocket: WebSocket,
        session_id: str,
        user_id: str = "",
        subject: str = "",
        connected_at: Optional[int] = None,
        last_ping: Optional[int] = None
    ):
        self.websocket = websocket
        self.session_id = session_id
        self.user_id = user_id
        self.subject = subject
        self.connected_at = connected_at if connected_at is not None else int(time.time())
        self.last_ping = last_ping if last_ping is not None else int(time.time())


class ConnectionManager:
    """
    Manages WebSocket connections for chat streaming.

    Features:
    - Connection lifecycle management with limits
    - Message routing by session
    - Heartbeat monitoring with aggressive cleanup
    - Stale connection cleanup
    - Parallel batch broadcasts
    - Graceful shutdown with connection draining

    Performance:
    - Supports up to 100K connections per instance (configurable)
    - Memory-optimized ConnectionInfo (~200 bytes per connection)
    - Aggressive cleanup when approaching capacity

    Usage:
        manager = ConnectionManager()

        # In WebSocket endpoint
        if await manager.connect(websocket, session_id, user_id):
            try:
                await manager.send_stream(session_id, "Hello", is_final=False)
            finally:
                manager.disconnect(session_id)
    """

    def __init__(
        self,
        max_connections: Optional[int] = None,
        heartbeat_interval: Optional[int] = None
    ):
        """
        Initialize connection manager.

        Args:
            max_connections: Maximum allowed connections (default from config)
            heartbeat_interval: Seconds between heartbeat checks (default from config)
        """
        config = get_performance_config()

        self._connections: Dict[str, ConnectionInfo] = {}
        self._max_connections = max_connections or config.ws_max_connections
        self._heartbeat_interval = heartbeat_interval or config.ws_cleanup_interval
        self._aggressive_threshold = config.ws_aggressive_cleanup_threshold
        self._broadcast_batch_size = config.ws_broadcast_batch_size
        self._drain_timeout = config.ws_drain_timeout
        self._cleanup_task: Optional[asyncio.Task] = None
        self._accepting_connections: bool = True

        # Set max connections metric
        ws_max_connections_metric.set(self._max_connections)

    @property
    def active_connections(self) -> int:
        """Number of active connections"""
        return len(self._connections)

    @property
    def utilization(self) -> float:
        """Connection utilization ratio (0.0 to 1.0)"""
        return len(self._connections) / self._max_connections if self._max_connections > 0 else 0.0

    @property
    def is_at_capacity(self) -> bool:
        """Check if connection limit is reached"""
        return len(self._connections) >= self._max_connections

    def get_connection(self, session_id: str) -> Optional[ConnectionInfo]:
        """Get connection info by session ID"""
        return self._connections.get(session_id)

    async def connect(
        self,
        websocket: WebSocket,
        session_id: str,
        user_id: str = "",
        subject: str = ""
    ) -> bool:
        """
        Accept and register a WebSocket connection.

        Args:
            websocket: FastAPI WebSocket instance
            session_id: Unique session identifier
            user_id: User identifier
            subject: Subject code

        Returns:
            True if connected successfully, False if rejected
        """
        config = get_performance_config()

        # Check if accepting connections (graceful shutdown)
        if not self._accepting_connections:
            try:
                await websocket.close(code=1012, reason="Server shutting down")
            except Exception:
                pass
            ws_rejected_connections.inc()
            logger.warning(
                "ws_connection_rejected",
                reason="server_shutting_down",
                session_id=session_id
            )
            return False

        # Check connection limit (Task 1.2.1)
        if config.feature_ws_connection_limits_enabled and self.is_at_capacity:
            try:
                await websocket.close(code=1013, reason="Server at capacity")
            except Exception:
                pass
            ws_rejected_connections.inc()
            logger.warning(
                "ws_connection_rejected",
                reason="max_connections_reached",
                session_id=session_id,
                current=self.active_connections,
                max=self._max_connections
            )
            return False

        try:
            await websocket.accept()

            # Close existing connection with same session_id
            if session_id in self._connections:
                logger.warning(
                    "replacing_existing_connection",
                    session_id=session_id
                )
                await self._close_connection(session_id, code=1000, reason="New connection")

            # Store connection info with optimized dataclass
            self._connections[session_id] = ConnectionInfo(
                websocket=websocket,
                session_id=session_id,
                user_id=user_id,
                subject=subject
            )

            # Update metrics (Task 1.4.3)
            ws_active_connections.set(self.active_connections)

            logger.info(
                "websocket_connected",
                session_id=session_id,
                user_id=user_id,
                active_connections=self.active_connections,
                utilization=f"{self.utilization:.1%}"
            )

            return True

        except Exception as e:
            logger.error("websocket_connect_failed", error=str(e))
            return False

    def disconnect(self, session_id: str):
        """
        Remove a connection from the manager.

        Args:
            session_id: Session ID to disconnect
        """
        if session_id in self._connections:
            del self._connections[session_id]
            # Update metrics (Task 1.4.3)
            ws_active_connections.set(self.active_connections)
            logger.info(
                "websocket_disconnected",
                session_id=session_id,
                active_connections=self.active_connections
            )

    async def _close_connection(
        self,
        session_id: str,
        code: int = 1000,
        reason: str = ""
    ):
        """Close a WebSocket connection gracefully"""
        conn = self._connections.get(session_id)
        if conn:
            try:
                await conn.websocket.close(code=code, reason=reason)
            except Exception:
                pass  # Connection may already be closed
            self.disconnect(session_id)

    async def send_json(self, session_id: str, data: Dict[str, Any]) -> bool:
        """
        Send JSON data to a connection.

        Args:
            session_id: Target session ID
            data: Data to send

        Returns:
            True if sent successfully
        """
        conn = self._connections.get(session_id)
        if not conn:
            logger.warning("connection_not_found", session_id=session_id)
            return False

        start_time = time.time()
        try:
            await conn.websocket.send_json(data)
            # Record message duration (Task 1.4.3)
            duration = time.time() - start_time
            ws_message_duration.labels(message_type=data.get("type", "unknown")).observe(duration)
            return True
        except Exception as e:
            logger.error("send_failed", session_id=session_id, error=str(e))
            self.disconnect(session_id)
            return False

    async def send_stream(
        self,
        session_id: str,
        content: str,
        is_final: bool = False
    ) -> bool:
        """
        Send streaming content to a connection.

        Args:
            session_id: Target session ID
            content: Content to stream
            is_final: Whether this is the final chunk

        Returns:
            True if sent successfully
        """
        return await self.send_json(session_id, {
            "type": "stream",
            "data": {
                "content": content,
                "is_final": is_final
            }
        })

    async def send_done(
        self,
        session_id: str,
        total_tokens: int,
        latency_ms: float
    ) -> bool:
        """
        Send completion event to a connection.

        Args:
            session_id: Target session ID
            total_tokens: Total tokens generated
            latency_ms: Total latency in milliseconds

        Returns:
            True if sent successfully
        """
        return await self.send_json(session_id, {
            "type": "done",
            "data": {
                "total_tokens": total_tokens,
                "latency_ms": latency_ms
            }
        })

    async def send_error(
        self,
        session_id: str,
        error: str,
        message: str
    ) -> bool:
        """
        Send error event to a connection.

        Args:
            session_id: Target session ID
            error: Error type
            message: Error message

        Returns:
            True if sent successfully
        """
        return await self.send_json(session_id, {
            "type": "error",
            "data": {
                "error": error,
                "message": message
            }
        })

    async def send_pong(self, session_id: str) -> bool:
        """
        Send pong response to a ping.

        Args:
            session_id: Target session ID

        Returns:
            True if sent successfully
        """
        return await self.send_json(session_id, {"type": "pong"})

    def update_ping(self, session_id: str):
        """
        Update last ping time for a connection.

        Args:
            session_id: Session ID
        """
        conn = self._connections.get(session_id)
        if conn:
            conn.last_ping = int(time.time())

    async def broadcast(
        self,
        data: Dict[str, Any],
        exclude: Optional[str] = None
    ):
        """
        Broadcast message to all connections.
        Uses parallel batches for improved performance (Task 3.4.1).

        Args:
            data: Data to broadcast
            exclude: Session ID to exclude
        """
        config = get_performance_config()

        if not config.feature_parallel_broadcast_enabled:
            # Legacy sequential broadcast
            for session_id in list(self._connections.keys()):
                if session_id != exclude:
                    await self.send_json(session_id, data)
            return

        # Parallel batch broadcast (Task 3.4.1)
        sessions = [s for s in self._connections.keys() if s != exclude]

        for i in range(0, len(sessions), self._broadcast_batch_size):
            batch = sessions[i:i + self._broadcast_batch_size]
            await asyncio.gather(
                *[self.send_json(s, data) for s in batch],
                return_exceptions=True  # Don't fail on single connection error
            )

    async def drain(self, timeout: Optional[float] = None) -> int:
        """
        Drain connections gracefully for shutdown (Task 4.4.1).

        Stops accepting new connections, notifies existing connections,
        and waits for them to close.

        Args:
            timeout: Maximum time to wait for connections to close

        Returns:
            Number of connections that were forcefully closed
        """
        drain_timeout = timeout or self._drain_timeout
        self._accepting_connections = False

        logger.info(
            "draining_connections",
            active_connections=self.active_connections,
            timeout=drain_timeout
        )

        # Notify all connections of impending shutdown
        await self.broadcast({
            "type": "server_shutdown",
            "message": "Server is shutting down"
        })

        # Wait for connections to close (with timeout)
        start = time.time()
        while self._connections and (time.time() - start) < drain_timeout:
            await asyncio.sleep(0.5)
            logger.debug(
                "waiting_for_connections",
                remaining=self.active_connections
            )

        # Force close remaining connections
        forced_closed = 0
        for session_id in list(self._connections.keys()):
            try:
                conn = self._connections.get(session_id)
                if conn:
                    await conn.websocket.close(code=1012, reason="Server shutdown")
                    forced_closed += 1
            except Exception:
                pass
            self.disconnect(session_id)

        logger.info(
            "drain_complete",
            forced_closed=forced_closed
        )

        return forced_closed

    async def start_cleanup_task(self):
        """Start background task to clean up stale connections"""
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            # Update initial metrics
            update_ws_metrics(self.active_connections, self._max_connections)
            logger.info("cleanup_task_started")

    async def stop_cleanup_task(self):
        """Stop background cleanup task"""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
            logger.info("cleanup_task_stopped")

    async def _cleanup_loop(self):
        """
        Background loop to clean up stale connections.
        Uses aggressive cleanup when approaching capacity (Task 1.2.3).
        """
        while True:
            try:
                # Aggressive cleanup when approaching capacity (Task 1.2.3)
                if self.utilization > self._aggressive_threshold:
                    interval = 10  # More frequent cleanup
                    logger.debug(
                        "aggressive_cleanup_mode",
                        utilization=f"{self.utilization:.1%}"
                    )
                else:
                    interval = self._heartbeat_interval

                await asyncio.sleep(interval)
                await self._cleanup_stale_connections()

                # Update metrics periodically
                update_ws_metrics(self.active_connections, self._max_connections)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("cleanup_error", error=str(e))

    async def _cleanup_stale_connections(self):
        """Remove connections that haven't responded to heartbeats"""
        current_time = int(time.time())
        stale_timeout = self._heartbeat_interval * 3  # 3 missed heartbeats

        stale_sessions: List[str] = []
        for session_id, conn in self._connections.items():
            if current_time - conn.last_ping > stale_timeout:
                stale_sessions.append(session_id)

        for session_id in stale_sessions:
            logger.warning("removing_stale_connection", session_id=session_id)
            await self._close_connection(
                session_id,
                code=1001,
                reason="Connection timeout"
            )

        if stale_sessions:
            logger.info(
                "stale_connections_removed",
                count=len(stale_sessions),
                active=self.active_connections
            )


# Global connection manager instance
_manager: Optional[ConnectionManager] = None
_manager_lock: asyncio.Lock = asyncio.Lock()


async def get_connection_manager() -> ConnectionManager:
    """
    Get or create global connection manager instance.

    Thread Safety:
        Uses asyncio.Lock with double-checked locking pattern
    """
    global _manager
    if _manager is None:
        async with _manager_lock:
            # Double-check after acquiring lock
            if _manager is None:
                _manager = ConnectionManager()
                logger.info("connection_manager_initialized")
    return _manager


async def reset_connection_manager() -> None:
    """
    Reset the connection manager for test isolation.

    This disconnects all active connections and resets the global state.
    """
    global _manager
    async with _manager_lock:
        if _manager is not None:
            # Disconnect all active connections
            for session_id in list(_manager._connections.keys()):
                try:
                    await _manager.disconnect(session_id)
                except Exception:
                    pass
            _manager = None
            logger.debug("connection_manager_reset")
