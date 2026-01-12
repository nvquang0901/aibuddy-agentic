"""A2A Communication Protocols."""

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

import structlog
from pydantic import BaseModel, Field

from agent_communication.models import (
    Message,
    MessageType,
    MessagePriority,
    AgentCard,
    DelegatedTask,
    Capability,
)

logger = structlog.get_logger(__name__)


@runtime_checkable
class MessageHandler(Protocol):
    """Protocol for message handlers."""

    async def handle(self, message: Message) -> Optional[Message]:
        """Handle a message and optionally return a response."""
        ...


@runtime_checkable
class AgentProtocol(Protocol):
    """Protocol that all agents must implement for A2A communication."""

    @property
    def agent_id(self) -> str:
        """Get agent ID."""
        ...

    @property
    def agent_card(self) -> AgentCard:
        """Get agent card."""
        ...

    async def receive_message(self, message: Message) -> Optional[Message]:
        """Receive and process a message."""
        ...

    async def send_message(self, message: Message) -> bool:
        """Send a message to another agent."""
        ...

    def get_capabilities(self) -> List[Capability]:
        """Get agent capabilities."""
        ...


@runtime_checkable
class TaskExecutor(Protocol):
    """Protocol for task execution."""

    async def execute(self, task: DelegatedTask) -> Any:
        """Execute a delegated task."""
        ...

    def can_execute(self, task: DelegatedTask) -> bool:
        """Check if can execute task."""
        ...


class A2AMessage(BaseModel):
    """Standard A2A message format (based on Google A2A spec)."""

    # Header
    version: str = Field(default="1.0")
    message_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    # Addressing
    from_agent: str
    to_agent: Optional[str] = None  # None for broadcast
    reply_to_message: Optional[str] = None

    # Content
    content_type: str = Field(default="application/json")
    content: Any = None

    # Metadata
    priority: MessagePriority = Field(default=MessagePriority.NORMAL)
    ttl_seconds: Optional[float] = None
    trace_id: Optional[str] = None
    span_id: Optional[str] = None

    def to_message(self) -> Message:
        """Convert to internal Message format."""
        return Message(
            id=self.message_id,
            type=MessageType.REQUEST,
            sender_id=self.from_agent,
            recipient_id=self.to_agent,
            reply_to=self.reply_to_message,
            body=self.content,
            content_type=self.content_type,
            priority=self.priority,
            ttl_seconds=self.ttl_seconds,
            created_at=self.timestamp,
            headers={
                "trace_id": self.trace_id or "",
                "span_id": self.span_id or "",
            },
        )

    @classmethod
    def from_message(cls, message: Message) -> "A2AMessage":
        """Create from internal Message format."""
        return cls(
            message_id=message.id,
            timestamp=message.created_at,
            from_agent=message.sender_id,
            to_agent=message.recipient_id,
            reply_to_message=message.reply_to,
            content_type=message.content_type,
            content=message.body,
            priority=message.priority,
            ttl_seconds=message.ttl_seconds,
            trace_id=message.headers.get("trace_id"),
            span_id=message.headers.get("span_id"),
        )


class RequestResponse(BaseModel):
    """Request-response pattern."""

    request: A2AMessage
    response: Optional[A2AMessage] = None
    status: str = Field(default="pending")  # pending, completed, failed, timeout
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class ProtocolHandler(ABC):
    """Base class for protocol handlers."""

    @property
    @abstractmethod
    def protocol_name(self) -> str:
        """Get protocol name."""
        pass

    @property
    @abstractmethod
    def protocol_version(self) -> str:
        """Get protocol version."""
        pass

    @abstractmethod
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle incoming message.

        Args:
            message: Incoming message

        Returns:
            Response message or None
        """
        pass

    @abstractmethod
    def can_handle(self, message: Message) -> bool:
        """Check if handler can handle message.

        Args:
            message: Message to check

        Returns:
            True if can handle
        """
        pass


class RequestResponseHandler(ProtocolHandler):
    """Handler for request-response pattern."""

    def __init__(self):
        """Initialize handler."""
        self._handlers: Dict[str, Callable] = {}
        self._pending_requests: Dict[str, RequestResponse] = {}

    @property
    def protocol_name(self) -> str:
        return "request-response"

    @property
    def protocol_version(self) -> str:
        return "1.0"

    def register_handler(self, subject: str, handler: Callable):
        """Register handler for subject.

        Args:
            subject: Message subject
            handler: Handler function
        """
        self._handlers[subject] = handler

    def can_handle(self, message: Message) -> bool:
        """Check if can handle message."""
        return message.type in [MessageType.REQUEST, MessageType.RESPONSE]

    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle request or response."""
        if message.type == MessageType.REQUEST:
            return await self._handle_request(message)
        elif message.type == MessageType.RESPONSE:
            return await self._handle_response(message)
        return None

    async def _handle_request(self, message: Message) -> Optional[Message]:
        """Handle request message."""
        handler = self._handlers.get(message.subject)
        if not handler:
            return message.create_reply(
                {"error": f"Unknown subject: {message.subject}"},
                type=MessageType.ERROR,
            )

        try:
            if asyncio.iscoroutinefunction(handler):
                result = await handler(message.body)
            else:
                result = handler(message.body)

            return message.create_reply(result)

        except Exception as e:
            logger.error(f"Request handler error: {e}")
            return message.create_reply(
                {"error": str(e)},
                type=MessageType.ERROR,
            )

    async def _handle_response(self, message: Message) -> Optional[Message]:
        """Handle response message."""
        if message.correlation_id in self._pending_requests:
            req = self._pending_requests.pop(message.correlation_id)
            req.response = A2AMessage.from_message(message)
            req.status = "completed"
            req.completed_at = datetime.utcnow()
        return None


class PubSubHandler(ProtocolHandler):
    """Handler for publish-subscribe pattern."""

    def __init__(self):
        """Initialize handler."""
        self._subscribers: Dict[str, List[Callable]] = {}

    @property
    def protocol_name(self) -> str:
        return "pub-sub"

    @property
    def protocol_version(self) -> str:
        return "1.0"

    def subscribe(self, topic: str, handler: Callable):
        """Subscribe to topic.

        Args:
            topic: Topic name
            handler: Handler function
        """
        if topic not in self._subscribers:
            self._subscribers[topic] = []
        self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Callable):
        """Unsubscribe from topic.

        Args:
            topic: Topic name
            handler: Handler function
        """
        if topic in self._subscribers:
            self._subscribers[topic] = [
                h for h in self._subscribers[topic] if h != handler
            ]

    def can_handle(self, message: Message) -> bool:
        """Check if can handle message."""
        return message.type in [MessageType.EVENT, MessageType.BROADCAST]

    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle event/broadcast message."""
        topic = message.subject or "default"
        handlers = self._subscribers.get(topic, [])

        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(message)
                else:
                    handler(message)
            except Exception as e:
                logger.error(f"PubSub handler error: {e}")

        return None


class HeartbeatHandler(ProtocolHandler):
    """Handler for heartbeat/health check."""

    def __init__(self, agent_id: str):
        """Initialize handler.

        Args:
            agent_id: This agent's ID
        """
        self.agent_id = agent_id
        self._last_heartbeats: Dict[str, datetime] = {}

    @property
    def protocol_name(self) -> str:
        return "heartbeat"

    @property
    def protocol_version(self) -> str:
        return "1.0"

    def can_handle(self, message: Message) -> bool:
        """Check if can handle message."""
        return message.type == MessageType.HEARTBEAT

    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle heartbeat message."""
        self._last_heartbeats[message.sender_id] = datetime.utcnow()

        # Reply with heartbeat response
        return message.create_reply({
            "agent_id": self.agent_id,
            "timestamp": datetime.utcnow().isoformat(),
            "status": "alive",
        })

    def get_last_heartbeat(self, agent_id: str) -> Optional[datetime]:
        """Get last heartbeat time for agent.

        Args:
            agent_id: Agent ID

        Returns:
            Last heartbeat time or None
        """
        return self._last_heartbeats.get(agent_id)


class ProtocolRouter:
    """Routes messages to appropriate protocol handlers."""

    def __init__(self):
        """Initialize router."""
        self._handlers: List[ProtocolHandler] = []

    def register(self, handler: ProtocolHandler):
        """Register a protocol handler.

        Args:
            handler: Handler to register
        """
        self._handlers.append(handler)
        logger.debug(
            "Protocol handler registered",
            protocol=handler.protocol_name,
            version=handler.protocol_version,
        )

    def unregister(self, handler: ProtocolHandler):
        """Unregister a handler.

        Args:
            handler: Handler to remove
        """
        if handler in self._handlers:
            self._handlers.remove(handler)

    async def route(self, message: Message) -> Optional[Message]:
        """Route message to appropriate handler.

        Args:
            message: Message to route

        Returns:
            Response message or None
        """
        for handler in self._handlers:
            if handler.can_handle(message):
                try:
                    response = await handler.handle_message(message)
                    if response:
                        return response
                except Exception as e:
                    logger.error(
                        f"Protocol handler error",
                        protocol=handler.protocol_name,
                        error=str(e),
                    )

        return None

    def get_handlers(self) -> List[ProtocolHandler]:
        """Get all registered handlers.

        Returns:
            List of handlers
        """
        return self._handlers.copy()


class A2AProtocolStack:
    """Complete A2A protocol stack."""

    def __init__(self, agent_id: str):
        """Initialize protocol stack.

        Args:
            agent_id: This agent's ID
        """
        self.agent_id = agent_id
        self.router = ProtocolRouter()

        # Register default handlers
        self._request_response = RequestResponseHandler()
        self._pub_sub = PubSubHandler()
        self._heartbeat = HeartbeatHandler(agent_id)

        self.router.register(self._request_response)
        self.router.register(self._pub_sub)
        self.router.register(self._heartbeat)

    def register_request_handler(self, subject: str, handler: Callable):
        """Register request handler.

        Args:
            subject: Message subject
            handler: Handler function
        """
        self._request_response.register_handler(subject, handler)

    def subscribe(self, topic: str, handler: Callable):
        """Subscribe to topic.

        Args:
            topic: Topic name
            handler: Handler function
        """
        self._pub_sub.subscribe(topic, handler)

    def unsubscribe(self, topic: str, handler: Callable):
        """Unsubscribe from topic.

        Args:
            topic: Topic name
            handler: Handler function
        """
        self._pub_sub.unsubscribe(topic, handler)

    async def process(self, message: Message) -> Optional[Message]:
        """Process incoming message.

        Args:
            message: Incoming message

        Returns:
            Response message or None
        """
        return await self.router.route(message)

    def add_handler(self, handler: ProtocolHandler):
        """Add custom protocol handler.

        Args:
            handler: Handler to add
        """
        self.router.register(handler)
