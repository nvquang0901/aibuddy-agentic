"""Agent Communication - Agent cards, message bus, task delegation, negotiation, and discovery."""

from agent_communication.models import (
    # Enums
    AgentStatus,
    MessageType,
    MessagePriority,
    TaskStatus,
    NegotiationStatus,
    CapabilityType,
    # Core models
    Capability,
    AgentEndpoint,
    AgentCard,
    Message,
    DelegatedTask,
    NegotiationProposal,
    Negotiation,
    DiscoveryQuery,
    DiscoveryResult,
    ChannelConfig,
    MessageDeliveryResult,
)

from agent_communication.card import (
    AgentCardBuilder,
    AgentCardManager,
    get_card_manager,
    create_agent_card,
    register_agent,
    get_agent,
)

from agent_communication.bus import (
    MessageQueue,
    MessageRouter,
    MessageBus,
    Subscription,
    get_message_bus,
    send_message,
    broadcast_message,
)

from agent_communication.delegation import (
    DelegationPolicy,
    DelegationResult,
    TaskDelegator,
    create_task,
)

from agent_communication.negotiation import (
    NegotiationStrategy,
    NegotiationResult,
    CapabilityNegotiator,
)

from agent_communication.discovery import (
    DiscoveryConfig,
    HealthCheckResult,
    AgentDiscoveryService,
    get_discovery_service,
    discover_agents,
)

from agent_communication.protocols import (
    MessageHandler,
    AgentProtocol,
    TaskExecutor,
    A2AMessage,
    RequestResponse,
    ProtocolHandler,
    RequestResponseHandler,
    PubSubHandler,
    HeartbeatHandler,
    ProtocolRouter,
    A2AProtocolStack,
)

from agent_communication.channels import (
    Channel,
    HTTPChannel,
    WebSocketChannel,
    InMemoryChannel,
    ChannelManager,
    create_channel,
)

__all__ = [
    # Enums
    "AgentStatus",
    "MessageType",
    "MessagePriority",
    "TaskStatus",
    "NegotiationStatus",
    "CapabilityType",
    # Core models
    "Capability",
    "AgentEndpoint",
    "AgentCard",
    "Message",
    "DelegatedTask",
    "NegotiationProposal",
    "Negotiation",
    "DiscoveryQuery",
    "DiscoveryResult",
    "ChannelConfig",
    "MessageDeliveryResult",
    # Agent Card
    "AgentCardBuilder",
    "AgentCardManager",
    "get_card_manager",
    "create_agent_card",
    "register_agent",
    "get_agent",
    # Message Bus
    "MessageQueue",
    "MessageRouter",
    "MessageBus",
    "Subscription",
    "get_message_bus",
    "send_message",
    "broadcast_message",
    # Task Delegation
    "DelegationPolicy",
    "DelegationResult",
    "TaskDelegator",
    "create_task",
    # Negotiation
    "NegotiationStrategy",
    "NegotiationResult",
    "CapabilityNegotiator",
    # Discovery
    "DiscoveryConfig",
    "HealthCheckResult",
    "AgentDiscoveryService",
    "get_discovery_service",
    "discover_agents",
    # Protocols
    "MessageHandler",
    "AgentProtocol",
    "TaskExecutor",
    "A2AMessage",
    "RequestResponse",
    "ProtocolHandler",
    "RequestResponseHandler",
    "PubSubHandler",
    "HeartbeatHandler",
    "ProtocolRouter",
    "A2AProtocolStack",
    # Channels
    "Channel",
    "HTTPChannel",
    "WebSocketChannel",
    "InMemoryChannel",
    "ChannelManager",
    "create_channel",
]

__version__ = "0.1.0"
