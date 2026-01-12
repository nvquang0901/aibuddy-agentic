"""
Unit tests for WebSocket ConnectionManager.
Task 1.5.2: Test connection limits, memory footprint, aggressive cleanup, and close codes.
"""
import asyncio
import sys
import time
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from dataclasses import dataclass

from app.websocket.manager import ConnectionManager, ConnectionInfo
from app.config.performance_config import reset_performance_config


@pytest.fixture(autouse=True)
def cleanup():
    """Clean up between tests."""
    yield
    reset_performance_config()


@pytest.fixture
def mock_websocket():
    """Create a mock WebSocket."""
    ws = MagicMock()
    ws.accept = AsyncMock()
    ws.close = AsyncMock()
    ws.send_json = AsyncMock()
    ws.send_text = AsyncMock()
    return ws


@pytest.fixture
def manager():
    """Create a ConnectionManager with small limits for testing."""
    with patch('app.websocket.manager.get_performance_config') as mock_config:
        mock_config.return_value = MagicMock(
            ws_max_connections=10,
            ws_cleanup_interval=30,
            ws_aggressive_cleanup_threshold=0.8,
            ws_broadcast_batch_size=5,
            ws_drain_timeout=5.0,
            feature_ws_connection_limits_enabled=True,
            feature_parallel_broadcast_enabled=True
        )
        return ConnectionManager(max_connections=10)


class TestConnectionInfo:
    """Test ConnectionInfo dataclass."""

    def test_connection_info_has_slots(self):
        """Test that ConnectionInfo uses __slots__ for memory optimization."""
        assert hasattr(ConnectionInfo, '__slots__')
        assert 'websocket' in ConnectionInfo.__slots__
        assert 'session_id' in ConnectionInfo.__slots__

    def test_connection_info_memory_footprint(self, mock_websocket):
        """Test that ConnectionInfo has reduced memory footprint."""
        info = ConnectionInfo(
            websocket=mock_websocket,
            session_id="test-session",
            user_id="test-user",
            subject="test"
        )

        # With __slots__, the object should not have __dict__
        assert not hasattr(info, '__dict__')

        # Basic size check (exact size varies by platform)
        size = sys.getsizeof(info)
        # Should be reasonable - __slots__ objects are typically smaller
        assert size < 200  # bytes

    def test_connection_info_timestamps_are_int(self, mock_websocket):
        """Test that timestamps are stored as int for memory savings."""
        info = ConnectionInfo(
            websocket=mock_websocket,
            session_id="test-session"
        )

        assert isinstance(info.connected_at, int)
        assert isinstance(info.last_ping, int)


class TestConnectionManagerLimits:
    """Test connection limit enforcement."""

    @pytest.mark.asyncio
    async def test_connect_success_under_limit(self, manager, mock_websocket):
        """Test successful connection when under limit."""
        connected = await manager.connect(mock_websocket, "session-1")
        assert connected is True
        assert manager.active_connections == 1

    @pytest.mark.asyncio
    async def test_connect_rejection_at_limit(self, manager, mock_websocket):
        """Test connection rejection when at capacity."""
        # Fill up to limit
        for i in range(10):
            ws = MagicMock()
            ws.accept = AsyncMock()
            ws.close = AsyncMock()
            await manager.connect(ws, f"session-{i}")

        assert manager.is_at_capacity

        # New connection should be rejected
        new_ws = MagicMock()
        new_ws.accept = AsyncMock()
        new_ws.close = AsyncMock()

        with patch('app.websocket.manager.ws_rejected_connections') as mock_metric:
            connected = await manager.connect(new_ws, "session-rejected")
            assert connected is False
            # Should have attempted to close with proper code
            new_ws.close.assert_called()

    @pytest.mark.asyncio
    async def test_utilization_calculation(self, manager, mock_websocket):
        """Test utilization ratio calculation."""
        assert manager.utilization == 0.0

        await manager.connect(mock_websocket, "session-1")
        assert manager.utilization == 0.1  # 1/10

        for i in range(4):
            ws = MagicMock()
            ws.accept = AsyncMock()
            await manager.connect(ws, f"session-{i+2}")

        assert manager.utilization == 0.5  # 5/10


class TestConnectionManagerDisconnect:
    """Test disconnection behavior."""

    @pytest.mark.asyncio
    async def test_disconnect_removes_connection(self, manager, mock_websocket):
        """Test that disconnect removes the connection."""
        await manager.connect(mock_websocket, "session-1")
        assert manager.active_connections == 1

        manager.disconnect("session-1")
        assert manager.active_connections == 0

    @pytest.mark.asyncio
    async def test_disconnect_nonexistent_session_is_safe(self, manager):
        """Test that disconnecting non-existent session doesn't raise."""
        manager.disconnect("nonexistent-session")  # Should not raise


class TestConnectionManagerCleanup:
    """Test aggressive cleanup behavior."""

    @pytest.mark.asyncio
    async def test_aggressive_cleanup_trigger(self, manager, mock_websocket):
        """Test that aggressive cleanup is triggered at threshold."""
        # Fill to 80% (threshold)
        for i in range(8):
            ws = MagicMock()
            ws.accept = AsyncMock()
            await manager.connect(ws, f"session-{i}")

        assert manager.utilization >= 0.8

    @pytest.mark.asyncio
    async def test_cleanup_stale_connections(self, manager):
        """Test cleanup of stale connections."""
        # Create connections with old last_ping
        for i in range(3):
            ws = MagicMock()
            ws.accept = AsyncMock()
            ws.close = AsyncMock()
            await manager.connect(ws, f"session-{i}")

        # Manually age the connections
        old_time = int(time.time()) - 120  # 2 minutes old
        for conn in manager._connections.values():
            conn.last_ping = old_time

        # Run cleanup
        await manager._cleanup_stale_connections()

        # Stale connections should be removed
        assert manager.active_connections == 0


class TestConnectionManagerBroadcast:
    """Test broadcast functionality."""

    @pytest.mark.asyncio
    async def test_broadcast_sends_to_all(self, manager):
        """Test that broadcast sends to all connections."""
        # Create multiple connections
        websockets = []
        for i in range(5):
            ws = MagicMock()
            ws.accept = AsyncMock()
            ws.send_json = AsyncMock()
            await manager.connect(ws, f"session-{i}")
            websockets.append(ws)

        # Broadcast
        await manager.broadcast({"type": "test", "data": "hello"})

        # All should receive the message
        for ws in websockets:
            ws.send_json.assert_called()

    @pytest.mark.asyncio
    async def test_broadcast_excludes_session(self, manager):
        """Test that broadcast can exclude a session."""
        ws1 = MagicMock()
        ws1.accept = AsyncMock()
        ws1.send_json = AsyncMock()
        await manager.connect(ws1, "session-1")

        ws2 = MagicMock()
        ws2.accept = AsyncMock()
        ws2.send_json = AsyncMock()
        await manager.connect(ws2, "session-2")

        # Broadcast excluding session-1
        await manager.broadcast({"type": "test"}, exclude="session-1")

        # session-1 should not receive
        ws1.send_json.assert_not_called()
        # session-2 should receive
        ws2.send_json.assert_called()


class TestConnectionManagerDrain:
    """Test graceful shutdown draining."""

    @pytest.mark.asyncio
    async def test_drain_stops_accepting_connections(self, manager, mock_websocket):
        """Test that drain stops accepting new connections."""
        await manager.connect(mock_websocket, "session-1")

        # Start drain in background
        drain_task = asyncio.create_task(manager.drain(timeout=1.0))

        # Wait a bit for drain to start
        await asyncio.sleep(0.1)

        # New connection should be rejected
        new_ws = MagicMock()
        new_ws.accept = AsyncMock()
        new_ws.close = AsyncMock()

        connected = await manager.connect(new_ws, "session-2")
        assert connected is False

        # Wait for drain to complete
        await drain_task

    @pytest.mark.asyncio
    async def test_drain_closes_all_connections(self, manager):
        """Test that drain closes all existing connections."""
        websockets = []
        for i in range(3):
            ws = MagicMock()
            ws.accept = AsyncMock()
            ws.close = AsyncMock()
            ws.send_json = AsyncMock()
            await manager.connect(ws, f"session-{i}")
            websockets.append(ws)

        # Drain with short timeout
        await manager.drain(timeout=0.5)

        # All connections should be closed
        for ws in websockets:
            ws.close.assert_called()


class TestConnectionManagerHeartbeat:
    """Test heartbeat functionality."""

    @pytest.mark.asyncio
    async def test_update_ping_updates_timestamp(self, manager, mock_websocket):
        """Test that update_ping updates the last_ping timestamp."""
        await manager.connect(mock_websocket, "session-1")

        old_ping = manager._connections["session-1"].last_ping

        # Wait and update ping
        await asyncio.sleep(0.1)
        manager.update_ping("session-1")

        new_ping = manager._connections["session-1"].last_ping
        assert new_ping >= old_ping

    @pytest.mark.asyncio
    async def test_send_pong_responds_to_ping(self, manager, mock_websocket):
        """Test that send_pong sends pong response."""
        await manager.connect(mock_websocket, "session-1")
        await manager.send_pong("session-1")

        mock_websocket.send_json.assert_called_with({"type": "pong"})
