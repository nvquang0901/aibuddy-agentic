"""Communication Channels - HTTP, WebSocket, gRPC support."""

import asyncio
import json
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import httpx
import structlog
from pydantic import BaseModel, Field

from agent_communication.models import (
    Message,
    MessageType,
    MessageDeliveryResult,
    ChannelConfig,
    AgentEndpoint,
)

logger = structlog.get_logger(__name__)


class Channel(ABC):
    """Abstract base class for communication channels."""

    @property
    @abstractmethod
    def channel_type(self) -> str:
        """Get channel type."""
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if connected."""
        pass

    @abstractmethod
    async def connect(self):
        """Establish connection."""
        pass

    @abstractmethod
    async def disconnect(self):
        """Close connection."""
        pass

    @abstractmethod
    async def send(self, message: Message) -> MessageDeliveryResult:
        """Send a message.

        Args:
            message: Message to send

        Returns:
            Delivery result
        """
        pass

    @abstractmethod
    async def receive(self, timeout: Optional[float] = None) -> Optional[Message]:
        """Receive a message.

        Args:
            timeout: Timeout in seconds

        Returns:
            Received message or None
        """
        pass


class HTTPChannel(Channel):
    """HTTP-based communication channel."""

    def __init__(
        self,
        endpoint: AgentEndpoint,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        """Initialize HTTP channel.

        Args:
            endpoint: Target endpoint
            timeout: Request timeout
            max_retries: Maximum retries
        """
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_retries = max_retries

        self._client: Optional[httpx.AsyncClient] = None
        self._connected = False

    @property
    def channel_type(self) -> str:
        return "http"

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self):
        """Create HTTP client."""
        if not self._client:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                base_url=self.endpoint.url,
            )
            self._connected = True
            logger.info("HTTP channel connected", url=self.endpoint.url)

    async def disconnect(self):
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
            self._connected = False
            logger.info("HTTP channel disconnected")

    async def send(self, message: Message) -> MessageDeliveryResult:
        """Send message via HTTP POST.

        Args:
            message: Message to send

        Returns:
            Delivery result
        """
        if not self._client:
            await self.connect()

        start_time = datetime.utcnow()
        retries = 0

        while retries <= self.max_retries:
            try:
                response = await self._client.post(
                    "/messages",
                    json=message.model_dump(mode="json"),
                )

                latency = (datetime.utcnow() - start_time).total_seconds() * 1000

                if response.status_code in [200, 201, 202]:
                    return MessageDeliveryResult(
                        message_id=message.id,
                        success=True,
                        recipient_id=message.recipient_id,
                        delivered_at=datetime.utcnow(),
                        latency_ms=latency,
                    )
                else:
                    return MessageDeliveryResult(
                        message_id=message.id,
                        success=False,
                        error=f"HTTP {response.status_code}: {response.text}",
                        latency_ms=latency,
                    )

            except httpx.TimeoutException:
                retries += 1
                if retries > self.max_retries:
                    return MessageDeliveryResult(
                        message_id=message.id,
                        success=False,
                        error="Request timeout",
                        latency_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
                    )
                await asyncio.sleep(1)

            except httpx.RequestError as e:
                return MessageDeliveryResult(
                    message_id=message.id,
                    success=False,
                    error=str(e),
                    latency_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
                )

        return MessageDeliveryResult(
            message_id=message.id,
            success=False,
            error="Max retries exceeded",
        )

    async def receive(self, timeout: Optional[float] = None) -> Optional[Message]:
        """HTTP doesn't support receiving (push-based).

        For HTTP, use polling or webhooks instead.
        """
        return None

    async def request(
        self,
        message: Message,
        timeout: Optional[float] = None,
    ) -> Optional[Message]:
        """Send request and wait for response.

        Args:
            message: Request message
            timeout: Response timeout

        Returns:
            Response message or None
        """
        if not self._client:
            await self.connect()

        try:
            response = await self._client.post(
                "/messages",
                json=message.model_dump(mode="json"),
                timeout=timeout or self.timeout,
            )

            if response.status_code in [200, 201]:
                data = response.json()
                return Message.model_validate(data)

        except Exception as e:
            logger.error(f"HTTP request failed: {e}")

        return None


class WebSocketChannel(Channel):
    """WebSocket-based communication channel."""

    def __init__(
        self,
        endpoint: AgentEndpoint,
        reconnect: bool = True,
        reconnect_delay: float = 5.0,
    ):
        """Initialize WebSocket channel.

        Args:
            endpoint: Target endpoint
            reconnect: Auto-reconnect on disconnect
            reconnect_delay: Delay between reconnect attempts
        """
        self.endpoint = endpoint
        self.reconnect = reconnect
        self.reconnect_delay = reconnect_delay

        self._ws = None
        self._connected = False
        self._receive_queue: asyncio.Queue = asyncio.Queue()
        self._receive_task: Optional[asyncio.Task] = None
        self._handlers: List[Callable] = []

    @property
    def channel_type(self) -> str:
        return "websocket"

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self):
        """Establish WebSocket connection."""
        try:
            import websockets
            ws_url = self.endpoint.url.replace("http", "ws")
            self._ws = await websockets.connect(ws_url)
            self._connected = True
            self._receive_task = asyncio.create_task(self._receive_loop())
            logger.info("WebSocket connected", url=ws_url)
        except ImportError:
            logger.error("websockets package not installed")
            raise
        except Exception as e:
            logger.error(f"WebSocket connection failed: {e}")
            raise

    async def disconnect(self):
        """Close WebSocket connection."""
        self._connected = False
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass

        if self._ws:
            await self._ws.close()
            self._ws = None

        logger.info("WebSocket disconnected")

    async def _receive_loop(self):
        """Background receive loop."""
        import websockets

        while self._connected:
            try:
                data = await self._ws.recv()
                message = Message.model_validate_json(data)
                await self._receive_queue.put(message)

                # Notify handlers
                for handler in self._handlers:
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(message)
                        else:
                            handler(message)
                    except Exception as e:
                        logger.error(f"Handler error: {e}")

            except websockets.ConnectionClosed:
                self._connected = False
                if self.reconnect:
                    await asyncio.sleep(self.reconnect_delay)
                    try:
                        await self.connect()
                    except Exception:
                        pass
                break
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"WebSocket receive error: {e}")

    async def send(self, message: Message) -> MessageDeliveryResult:
        """Send message via WebSocket.

        Args:
            message: Message to send

        Returns:
            Delivery result
        """
        if not self._connected or not self._ws:
            return MessageDeliveryResult(
                message_id=message.id,
                success=False,
                error="Not connected",
            )

        start_time = datetime.utcnow()

        try:
            await self._ws.send(message.model_dump_json())
            latency = (datetime.utcnow() - start_time).total_seconds() * 1000

            return MessageDeliveryResult(
                message_id=message.id,
                success=True,
                recipient_id=message.recipient_id,
                delivered_at=datetime.utcnow(),
                latency_ms=latency,
            )

        except Exception as e:
            return MessageDeliveryResult(
                message_id=message.id,
                success=False,
                error=str(e),
                latency_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
            )

    async def receive(self, timeout: Optional[float] = None) -> Optional[Message]:
        """Receive message from queue.

        Args:
            timeout: Timeout in seconds

        Returns:
            Received message or None
        """
        try:
            if timeout:
                return await asyncio.wait_for(
                    self._receive_queue.get(),
                    timeout=timeout,
                )
            else:
                return await self._receive_queue.get()
        except asyncio.TimeoutError:
            return None

    def on_message(self, handler: Callable):
        """Register message handler.

        Args:
            handler: Handler function
        """
        self._handlers.append(handler)


class InMemoryChannel(Channel):
    """In-memory channel for testing and local agents."""

    _channels: Dict[str, "InMemoryChannel"] = {}

    def __init__(self, agent_id: str):
        """Initialize in-memory channel.

        Args:
            agent_id: This agent's ID
        """
        self.agent_id = agent_id
        self._queue: asyncio.Queue = asyncio.Queue()
        self._connected = False
        InMemoryChannel._channels[agent_id] = self

    @property
    def channel_type(self) -> str:
        return "memory"

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self):
        """Mark as connected."""
        self._connected = True

    async def disconnect(self):
        """Mark as disconnected."""
        self._connected = False
        InMemoryChannel._channels.pop(self.agent_id, None)

    async def send(self, message: Message) -> MessageDeliveryResult:
        """Send message to target agent's queue.

        Args:
            message: Message to send

        Returns:
            Delivery result
        """
        start_time = datetime.utcnow()

        if not message.recipient_id:
            # Broadcast to all
            for agent_id, channel in InMemoryChannel._channels.items():
                if agent_id != self.agent_id:
                    await channel._queue.put(message)
        else:
            target = InMemoryChannel._channels.get(message.recipient_id)
            if not target:
                return MessageDeliveryResult(
                    message_id=message.id,
                    success=False,
                    error=f"Agent not found: {message.recipient_id}",
                )
            await target._queue.put(message)

        latency = (datetime.utcnow() - start_time).total_seconds() * 1000

        return MessageDeliveryResult(
            message_id=message.id,
            success=True,
            recipient_id=message.recipient_id,
            delivered_at=datetime.utcnow(),
            latency_ms=latency,
        )

    async def receive(self, timeout: Optional[float] = None) -> Optional[Message]:
        """Receive message from queue.

        Args:
            timeout: Timeout in seconds

        Returns:
            Received message or None
        """
        try:
            if timeout:
                return await asyncio.wait_for(
                    self._queue.get(),
                    timeout=timeout,
                )
            else:
                return await self._queue.get()
        except asyncio.TimeoutError:
            return None


class ChannelManager:
    """Manages multiple communication channels."""

    def __init__(self):
        """Initialize channel manager."""
        self._channels: Dict[str, Channel] = {}
        self._default_channel: Optional[str] = None

    def add_channel(
        self,
        name: str,
        channel: Channel,
        set_default: bool = False,
    ):
        """Add a channel.

        Args:
            name: Channel name
            channel: Channel instance
            set_default: Set as default
        """
        self._channels[name] = channel
        if set_default or self._default_channel is None:
            self._default_channel = name

    def get_channel(self, name: Optional[str] = None) -> Optional[Channel]:
        """Get channel by name.

        Args:
            name: Channel name (None = default)

        Returns:
            Channel or None
        """
        name = name or self._default_channel
        return self._channels.get(name) if name else None

    async def connect_all(self):
        """Connect all channels."""
        for name, channel in self._channels.items():
            try:
                await channel.connect()
            except Exception as e:
                logger.error(f"Failed to connect channel {name}: {e}")

    async def disconnect_all(self):
        """Disconnect all channels."""
        for name, channel in self._channels.items():
            try:
                await channel.disconnect()
            except Exception as e:
                logger.error(f"Failed to disconnect channel {name}: {e}")

    async def send(
        self,
        message: Message,
        channel_name: Optional[str] = None,
    ) -> MessageDeliveryResult:
        """Send message via channel.

        Args:
            message: Message to send
            channel_name: Channel name (None = default)

        Returns:
            Delivery result
        """
        channel = self.get_channel(channel_name)
        if not channel:
            return MessageDeliveryResult(
                message_id=message.id,
                success=False,
                error=f"Channel not found: {channel_name}",
            )
        return await channel.send(message)

    def list_channels(self) -> List[str]:
        """List channel names.

        Returns:
            List of channel names
        """
        return list(self._channels.keys())


def create_channel(
    config: ChannelConfig,
    endpoint: Optional[AgentEndpoint] = None,
) -> Channel:
    """Create channel from config.

    Args:
        config: Channel configuration
        endpoint: Target endpoint

    Returns:
        Channel instance
    """
    endpoint = endpoint or AgentEndpoint(
        protocol=config.channel_type,
        host=config.host,
        port=config.port,
    )

    if config.channel_type == "http":
        return HTTPChannel(
            endpoint=endpoint,
            timeout=config.timeout_seconds,
            max_retries=config.retry_attempts,
        )
    elif config.channel_type == "websocket":
        return WebSocketChannel(
            endpoint=endpoint,
            reconnect=True,
            reconnect_delay=config.retry_delay_seconds,
        )
    elif config.channel_type == "memory":
        return InMemoryChannel(agent_id="default")
    else:
        raise ValueError(f"Unknown channel type: {config.channel_type}")
