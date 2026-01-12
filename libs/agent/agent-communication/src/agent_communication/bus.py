"""Message Bus - Centralized message routing between agents."""

import asyncio
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import structlog
from pydantic import BaseModel, Field

from agent_communication.models import (
    Message,
    MessageType,
    MessagePriority,
    MessageDeliveryResult,
    AgentCard,
)

logger = structlog.get_logger(__name__)


class Subscription(BaseModel):
    """Message subscription."""

    subscriber_id: str
    message_types: List[MessageType] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    filter_func: Optional[str] = None  # Serialized filter function name
    created_at: datetime = Field(default_factory=datetime.utcnow)


class MessageQueue:
    """Priority queue for messages."""

    def __init__(self, max_size: int = 10000):
        """Initialize queue.

        Args:
            max_size: Maximum queue size
        """
        self.max_size = max_size
        self._queues: Dict[MessagePriority, asyncio.Queue] = {
            priority: asyncio.Queue(maxsize=max_size // 5)
            for priority in MessagePriority
        }
        self._priority_order = [
            MessagePriority.CRITICAL,
            MessagePriority.URGENT,
            MessagePriority.HIGH,
            MessagePriority.NORMAL,
            MessagePriority.LOW,
        ]

    async def put(self, message: Message):
        """Add message to queue.

        Args:
            message: Message to queue
        """
        queue = self._queues[message.priority]
        await queue.put(message)

    async def get(self, timeout: Optional[float] = None) -> Optional[Message]:
        """Get highest priority message.

        Args:
            timeout: Timeout in seconds

        Returns:
            Message or None if timeout
        """
        # Check queues in priority order
        for priority in self._priority_order:
            queue = self._queues[priority]
            if not queue.empty():
                return await queue.get()

        # Wait for any message
        try:
            # Create tasks for all queues
            tasks = [
                asyncio.create_task(queue.get())
                for queue in self._queues.values()
            ]

            done, pending = await asyncio.wait(
                tasks,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            # Cancel pending tasks
            for task in pending:
                task.cancel()

            # Return first completed
            if done:
                return done.pop().result()

        except asyncio.TimeoutError:
            pass

        return None

    def size(self) -> int:
        """Get total queue size."""
        return sum(q.qsize() for q in self._queues.values())

    def is_empty(self) -> bool:
        """Check if all queues are empty."""
        return all(q.empty() for q in self._queues.values())


class MessageRouter:
    """Routes messages to appropriate handlers."""

    def __init__(self):
        """Initialize router."""
        self._handlers: Dict[str, List[Callable]] = defaultdict(list)
        self._type_handlers: Dict[MessageType, List[Callable]] = defaultdict(list)
        self._topic_handlers: Dict[str, List[Callable]] = defaultdict(list)
        self._global_handlers: List[Callable] = []

    def register_handler(
        self,
        handler: Callable,
        agent_id: Optional[str] = None,
        message_type: Optional[MessageType] = None,
        topic: Optional[str] = None,
    ):
        """Register a message handler.

        Args:
            handler: Handler function
            agent_id: Target agent ID
            message_type: Message type filter
            topic: Topic filter
        """
        if agent_id:
            self._handlers[agent_id].append(handler)
        elif message_type:
            self._type_handlers[message_type].append(handler)
        elif topic:
            self._topic_handlers[topic].append(handler)
        else:
            self._global_handlers.append(handler)

    def unregister_handler(self, handler: Callable):
        """Unregister a handler.

        Args:
            handler: Handler to remove
        """
        for handlers in self._handlers.values():
            if handler in handlers:
                handlers.remove(handler)

        for handlers in self._type_handlers.values():
            if handler in handlers:
                handlers.remove(handler)

        for handlers in self._topic_handlers.values():
            if handler in handlers:
                handlers.remove(handler)

        if handler in self._global_handlers:
            self._global_handlers.remove(handler)

    async def route(self, message: Message) -> List[Callable]:
        """Get handlers for a message.

        Args:
            message: Message to route

        Returns:
            List of handlers
        """
        handlers = []

        # Agent-specific handlers
        if message.recipient_id and message.recipient_id in self._handlers:
            handlers.extend(self._handlers[message.recipient_id])

        # Type-specific handlers
        if message.type in self._type_handlers:
            handlers.extend(self._type_handlers[message.type])

        # Topic handlers (from subject)
        if message.subject:
            for topic, topic_handlers in self._topic_handlers.items():
                if topic in message.subject:
                    handlers.extend(topic_handlers)

        # Global handlers
        handlers.extend(self._global_handlers)

        return handlers


class MessageBus:
    """Centralized message bus for agent communication."""

    def __init__(
        self,
        max_queue_size: int = 10000,
        delivery_timeout: float = 30.0,
        max_retries: int = 3,
    ):
        """Initialize message bus.

        Args:
            max_queue_size: Maximum queue size
            delivery_timeout: Delivery timeout in seconds
            max_retries: Maximum delivery retries
        """
        self.delivery_timeout = delivery_timeout
        self.max_retries = max_retries

        self._queue = MessageQueue(max_queue_size)
        self._router = MessageRouter()
        self._subscriptions: Dict[str, List[Subscription]] = defaultdict(list)
        self._pending_acks: Dict[str, asyncio.Future] = {}
        self._message_history: List[Message] = []
        self._max_history = 1000

        self._running = False
        self._processor_task: Optional[asyncio.Task] = None

        # Metrics
        self._sent_count = 0
        self._delivered_count = 0
        self._failed_count = 0
        self._ack_count = 0

        # Listeners
        self._listeners: List[Callable] = []

    async def start(self):
        """Start message bus."""
        if self._running:
            return

        self._running = True
        self._processor_task = asyncio.create_task(self._process_loop())
        logger.info("Message bus started")

    async def stop(self):
        """Stop message bus."""
        self._running = False
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
        logger.info("Message bus stopped")

    async def _process_loop(self):
        """Main message processing loop."""
        while self._running:
            try:
                message = await self._queue.get(timeout=1.0)
                if message:
                    await self._deliver_message(message)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Message processing error: {e}")

    async def _deliver_message(self, message: Message):
        """Deliver a message to handlers.

        Args:
            message: Message to deliver
        """
        if message.is_expired:
            logger.warning("Message expired", message_id=message.id)
            self._failed_count += 1
            return

        handlers = await self._router.route(message)

        if not handlers:
            logger.warning("No handlers for message", message_id=message.id)
            self._failed_count += 1
            return

        message.delivered_at = datetime.utcnow()
        success = False

        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(message)
                else:
                    handler(message)
                success = True
            except Exception as e:
                logger.error(f"Handler error: {e}", message_id=message.id)

        if success:
            self._delivered_count += 1
            await self._notify_listeners("delivered", message)
        else:
            self._failed_count += 1
            await self._notify_listeners("failed", message)

    async def send(
        self,
        message: Message,
        wait_for_ack: bool = False,
        timeout: Optional[float] = None,
    ) -> MessageDeliveryResult:
        """Send a message.

        Args:
            message: Message to send
            wait_for_ack: Wait for acknowledgment
            timeout: Timeout in seconds

        Returns:
            MessageDeliveryResult
        """
        start_time = datetime.utcnow()
        self._sent_count += 1

        # Store in history
        self._message_history.append(message)
        if len(self._message_history) > self._max_history:
            self._message_history = self._message_history[-self._max_history:]

        # Queue message
        await self._queue.put(message)
        await self._notify_listeners("sent", message)

        # Wait for ack if required
        if wait_for_ack and message.requires_ack:
            ack_future: asyncio.Future = asyncio.get_event_loop().create_future()
            self._pending_acks[message.id] = ack_future

            try:
                await asyncio.wait_for(
                    ack_future,
                    timeout=timeout or self.delivery_timeout,
                )
                latency = (datetime.utcnow() - start_time).total_seconds() * 1000
                return MessageDeliveryResult(
                    message_id=message.id,
                    success=True,
                    recipient_id=message.recipient_id,
                    delivered_at=message.delivered_at,
                    acknowledged_at=datetime.utcnow(),
                    latency_ms=latency,
                )
            except asyncio.TimeoutError:
                self._pending_acks.pop(message.id, None)
                return MessageDeliveryResult(
                    message_id=message.id,
                    success=False,
                    error="Acknowledgment timeout",
                    latency_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
                )

        latency = (datetime.utcnow() - start_time).total_seconds() * 1000
        return MessageDeliveryResult(
            message_id=message.id,
            success=True,
            latency_ms=latency,
        )

    async def acknowledge(self, message_id: str, sender_id: str):
        """Acknowledge a message.

        Args:
            message_id: Message ID
            sender_id: Sender of acknowledgment
        """
        self._ack_count += 1

        if message_id in self._pending_acks:
            future = self._pending_acks.pop(message_id)
            if not future.done():
                future.set_result(True)

        # Send ack message back
        ack_message = Message(
            type=MessageType.ACKNOWLEDGMENT,
            sender_id=sender_id,
            correlation_id=message_id,
            body={"acknowledged": True},
        )
        await self._queue.put(ack_message)

    async def broadcast(
        self,
        sender_id: str,
        body: Any,
        subject: Optional[str] = None,
        priority: MessagePriority = MessagePriority.NORMAL,
    ) -> Message:
        """Broadcast a message to all subscribers.

        Args:
            sender_id: Sender ID
            body: Message body
            subject: Message subject
            priority: Priority

        Returns:
            Broadcast message
        """
        message = Message(
            type=MessageType.BROADCAST,
            sender_id=sender_id,
            recipient_id=None,
            subject=subject,
            body=body,
            priority=priority,
        )

        await self.send(message)
        return message

    async def request(
        self,
        sender_id: str,
        recipient_id: str,
        body: Any,
        timeout: Optional[float] = None,
    ) -> Optional[Message]:
        """Send a request and wait for response.

        Args:
            sender_id: Sender ID
            recipient_id: Recipient ID
            body: Request body
            timeout: Timeout in seconds

        Returns:
            Response message or None
        """
        request_message = Message(
            type=MessageType.REQUEST,
            sender_id=sender_id,
            recipient_id=recipient_id,
            body=body,
            requires_ack=True,
        )

        # Create future for response
        response_future: asyncio.Future = asyncio.get_event_loop().create_future()

        async def response_handler(msg: Message):
            if msg.correlation_id == request_message.id and msg.type == MessageType.RESPONSE:
                if not response_future.done():
                    response_future.set_result(msg)

        self._router.register_handler(response_handler, agent_id=sender_id)

        try:
            await self.send(request_message)
            response = await asyncio.wait_for(
                response_future,
                timeout=timeout or self.delivery_timeout,
            )
            return response
        except asyncio.TimeoutError:
            return None
        finally:
            self._router.unregister_handler(response_handler)

    def subscribe(
        self,
        subscriber_id: str,
        handler: Callable,
        message_types: Optional[List[MessageType]] = None,
        topics: Optional[List[str]] = None,
    ) -> Subscription:
        """Subscribe to messages.

        Args:
            subscriber_id: Subscriber agent ID
            handler: Message handler
            message_types: Message types to subscribe to
            topics: Topics to subscribe to

        Returns:
            Subscription
        """
        subscription = Subscription(
            subscriber_id=subscriber_id,
            message_types=message_types or [],
            topics=topics or [],
        )

        self._subscriptions[subscriber_id].append(subscription)

        # Register handler
        if message_types:
            for msg_type in message_types:
                self._router.register_handler(handler, message_type=msg_type)
        elif topics:
            for topic in topics:
                self._router.register_handler(handler, topic=topic)
        else:
            self._router.register_handler(handler, agent_id=subscriber_id)

        logger.info(
            "Agent subscribed",
            subscriber_id=subscriber_id,
            message_types=[mt.value for mt in (message_types or [])],
            topics=topics,
        )

        return subscription

    def unsubscribe(self, subscriber_id: str):
        """Unsubscribe from messages.

        Args:
            subscriber_id: Subscriber agent ID
        """
        self._subscriptions.pop(subscriber_id, None)
        logger.info("Agent unsubscribed", subscriber_id=subscriber_id)

    def add_listener(self, callback: Callable):
        """Add event listener.

        Args:
            callback: Callback function(event_type, message)
        """
        self._listeners.append(callback)

    async def _notify_listeners(self, event_type: str, message: Message):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(event_type, message)
                else:
                    listener(event_type, message)
            except Exception as e:
                logger.warning(f"Listener error: {e}")

    def get_message(self, message_id: str) -> Optional[Message]:
        """Get message from history.

        Args:
            message_id: Message ID

        Returns:
            Message or None
        """
        for msg in reversed(self._message_history):
            if msg.id == message_id:
                return msg
        return None

    def get_metrics(self) -> Dict[str, Any]:
        """Get bus metrics.

        Returns:
            Metrics dict
        """
        return {
            "sent": self._sent_count,
            "delivered": self._delivered_count,
            "failed": self._failed_count,
            "acknowledged": self._ack_count,
            "queue_size": self._queue.size(),
            "subscriptions": sum(len(s) for s in self._subscriptions.values()),
            "delivery_rate": self._delivered_count / self._sent_count if self._sent_count > 0 else 0,
        }


# Global message bus
_default_bus: Optional[MessageBus] = None


def get_message_bus() -> MessageBus:
    """Get the global message bus.

    Returns:
        MessageBus instance
    """
    global _default_bus
    if _default_bus is None:
        _default_bus = MessageBus()
    return _default_bus


async def send_message(message: Message, **kwargs) -> MessageDeliveryResult:
    """Send a message via global bus.

    Args:
        message: Message to send
        **kwargs: Additional arguments

    Returns:
        MessageDeliveryResult
    """
    bus = get_message_bus()
    return await bus.send(message, **kwargs)


async def broadcast_message(
    sender_id: str,
    body: Any,
    **kwargs,
) -> Message:
    """Broadcast a message.

    Args:
        sender_id: Sender ID
        body: Message body
        **kwargs: Additional arguments

    Returns:
        Broadcast message
    """
    bus = get_message_bus()
    return await bus.broadcast(sender_id, body, **kwargs)


async def reset_message_bus() -> None:
    """Reset the global message bus for test isolation."""
    global _default_bus
    if _default_bus is not None:
        await _default_bus.stop()
        _default_bus = None
