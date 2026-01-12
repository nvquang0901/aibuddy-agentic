"""Core data models for Agent-to-Agent Communication."""

import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Union

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    """Agent availability status."""

    ONLINE = "online"
    OFFLINE = "offline"
    BUSY = "busy"
    MAINTENANCE = "maintenance"
    DEGRADED = "degraded"


class MessageType(str, Enum):
    """Types of inter-agent messages."""

    REQUEST = "request"  # Request for action
    RESPONSE = "response"  # Response to request
    EVENT = "event"  # Event notification
    BROADCAST = "broadcast"  # Broadcast to all
    HEARTBEAT = "heartbeat"  # Health check
    DISCOVERY = "discovery"  # Agent discovery
    NEGOTIATION = "negotiation"  # Capability negotiation
    DELEGATION = "delegation"  # Task delegation
    ACKNOWLEDGMENT = "acknowledgment"  # Message acknowledgment
    ERROR = "error"  # Error message


class MessagePriority(str, Enum):
    """Message priority levels."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"
    CRITICAL = "critical"


class TaskStatus(str, Enum):
    """Task delegation status."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DELEGATED = "delegated"  # Re-delegated to another agent


class NegotiationStatus(str, Enum):
    """Negotiation status."""

    INITIATED = "initiated"
    PROPOSED = "proposed"
    COUNTER_PROPOSED = "counter_proposed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EXPIRED = "expired"


class CapabilityType(str, Enum):
    """Types of agent capabilities."""

    TOOL = "tool"  # Can use specific tools
    SKILL = "skill"  # Has specific skills
    DOMAIN = "domain"  # Domain expertise
    LANGUAGE = "language"  # Language support
    MODEL = "model"  # LLM model access
    INTEGRATION = "integration"  # External integrations
    RESOURCE = "resource"  # Resource access


class Capability(BaseModel):
    """Agent capability definition."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    type: CapabilityType
    version: str = Field(default="1.0.0")
    description: Optional[str] = None

    # Capability details
    parameters: Dict[str, Any] = Field(default_factory=dict)
    constraints: Dict[str, Any] = Field(default_factory=dict)

    # Performance metrics
    avg_latency_ms: Optional[float] = None
    success_rate: Optional[float] = Field(default=None, ge=0, le=1)
    cost_per_call: Optional[float] = None

    # Availability
    rate_limit: Optional[int] = Field(default=None, description="Calls per minute")
    available: bool = Field(default=True)

    # Metadata
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentEndpoint(BaseModel):
    """Agent communication endpoint."""

    protocol: str = Field(default="http", description="http, https, ws, wss, grpc")
    host: str
    port: int
    path: str = Field(default="/")
    health_path: str = Field(default="/health")

    @property
    def url(self) -> str:
        """Get full URL."""
        return f"{self.protocol}://{self.host}:{self.port}{self.path}"

    @property
    def health_url(self) -> str:
        """Get health check URL."""
        return f"{self.protocol}://{self.host}:{self.port}{self.health_path}"


class AgentCard(BaseModel):
    """Standardized agent metadata and capabilities (like a business card)."""

    # Identity
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    version: str = Field(default="1.0.0")
    description: Optional[str] = None

    # Type and role
    agent_type: str = Field(default="generic")
    roles: List[str] = Field(default_factory=list)

    # Communication
    endpoints: List[AgentEndpoint] = Field(default_factory=list)
    preferred_protocol: str = Field(default="http")

    # Capabilities
    capabilities: List[Capability] = Field(default_factory=list)
    supported_message_types: List[MessageType] = Field(
        default_factory=lambda: [MessageType.REQUEST, MessageType.RESPONSE]
    )

    # Constraints
    max_concurrent_tasks: int = Field(default=10)
    max_message_size_kb: int = Field(default=1024)
    timeout_seconds: float = Field(default=30.0)

    # Status
    status: AgentStatus = Field(default=AgentStatus.ONLINE)
    load: float = Field(default=0.0, ge=0, le=1, description="Current load 0-1")

    # Trust and security
    trust_level: int = Field(default=1, ge=0, le=10)
    requires_authentication: bool = Field(default=False)
    public_key: Optional[str] = Field(default=None)

    # Metadata
    owner: Optional[str] = None
    organization: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    last_seen_at: Optional[datetime] = None

    def has_capability(self, name: str) -> bool:
        """Check if agent has a capability."""
        return any(c.name == name for c in self.capabilities)

    def get_capability(self, name: str) -> Optional[Capability]:
        """Get capability by name."""
        for cap in self.capabilities:
            if cap.name == name:
                return cap
        return None

    @property
    def is_available(self) -> bool:
        """Check if agent is available for work."""
        return self.status == AgentStatus.ONLINE and self.load < 0.9

    @property
    def primary_endpoint(self) -> Optional[AgentEndpoint]:
        """Get primary endpoint."""
        return self.endpoints[0] if self.endpoints else None


class Message(BaseModel):
    """Inter-agent message."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: MessageType = Field(default=MessageType.REQUEST)
    priority: MessagePriority = Field(default=MessagePriority.NORMAL)

    # Routing
    sender_id: str
    recipient_id: Optional[str] = Field(default=None, description="None for broadcast")
    correlation_id: Optional[str] = Field(default=None, description="Links related messages")
    reply_to: Optional[str] = Field(default=None, description="Message ID to reply to")

    # Content
    subject: Optional[str] = None
    body: Any = None
    content_type: str = Field(default="application/json")

    # Delivery
    requires_ack: bool = Field(default=False)
    ttl_seconds: Optional[float] = Field(default=None, description="Time to live")
    retry_count: int = Field(default=0)
    max_retries: int = Field(default=3)

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    delivered_at: Optional[datetime] = None
    acknowledged_at: Optional[datetime] = None

    # Metadata
    headers: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if message has expired."""
        if self.expires_at:
            return datetime.utcnow() > self.expires_at
        if self.ttl_seconds:
            return (datetime.utcnow() - self.created_at).total_seconds() > self.ttl_seconds
        return False

    def create_reply(self, body: Any, type: MessageType = MessageType.RESPONSE) -> "Message":
        """Create a reply message."""
        return Message(
            type=type,
            sender_id=self.recipient_id or "",
            recipient_id=self.sender_id,
            correlation_id=self.correlation_id or self.id,
            reply_to=self.id,
            body=body,
        )


class DelegatedTask(BaseModel):
    """Task delegated between agents."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Task definition
    name: str
    description: Optional[str] = None
    task_type: str = Field(default="generic")

    # Delegation chain
    originator_id: str  # Original requester
    delegator_id: str  # Agent delegating
    delegate_id: Optional[str] = None  # Agent receiving delegation
    delegation_chain: List[str] = Field(default_factory=list)

    # Task content
    input_data: Any = None
    output_data: Any = None
    context: Dict[str, Any] = Field(default_factory=dict)

    # Requirements
    required_capabilities: List[str] = Field(default_factory=list)
    constraints: Dict[str, Any] = Field(default_factory=dict)
    priority: MessagePriority = Field(default=MessagePriority.NORMAL)

    # Status
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    progress: float = Field(default=0.0, ge=0, le=1)
    status_message: Optional[str] = None

    # Timing
    timeout_seconds: float = Field(default=300.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    accepted_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    deadline: Optional[datetime] = None

    # Results
    result: Any = None
    error: Optional[str] = None

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if task has expired."""
        if self.deadline and datetime.utcnow() > self.deadline:
            return True
        elapsed = (datetime.utcnow() - self.created_at).total_seconds()
        return elapsed > self.timeout_seconds

    @property
    def delegation_depth(self) -> int:
        """Get delegation depth."""
        return len(self.delegation_chain)


class NegotiationProposal(BaseModel):
    """Proposal in capability negotiation."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Parties
    proposer_id: str
    recipient_id: str
    negotiation_id: str

    # Proposal content
    requested_capabilities: List[str] = Field(default_factory=list)
    offered_capabilities: List[str] = Field(default_factory=list)
    terms: Dict[str, Any] = Field(default_factory=dict)

    # Status
    status: NegotiationStatus = Field(default=NegotiationStatus.PROPOSED)
    counter_proposal_id: Optional[str] = None

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: datetime = Field(
        default_factory=lambda: datetime.utcnow() + timedelta(minutes=5)
    )
    responded_at: Optional[datetime] = None

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if proposal has expired."""
        return datetime.utcnow() > self.expires_at


class Negotiation(BaseModel):
    """Capability negotiation session."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # Parties
    initiator_id: str
    participant_ids: List[str] = Field(default_factory=list)

    # Negotiation content
    topic: str
    objective: Optional[str] = None
    proposals: List[NegotiationProposal] = Field(default_factory=list)

    # Status
    status: NegotiationStatus = Field(default=NegotiationStatus.INITIATED)
    final_agreement: Optional[Dict[str, Any]] = None

    # Timing
    created_at: datetime = Field(default_factory=datetime.utcnow)
    timeout_seconds: float = Field(default=300.0)
    completed_at: Optional[datetime] = None

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if negotiation has expired."""
        elapsed = (datetime.utcnow() - self.created_at).total_seconds()
        return elapsed > self.timeout_seconds

    @property
    def latest_proposal(self) -> Optional[NegotiationProposal]:
        """Get the latest proposal."""
        return self.proposals[-1] if self.proposals else None


class DiscoveryQuery(BaseModel):
    """Query for agent discovery."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    requester_id: str

    # Search criteria
    capability_names: List[str] = Field(default_factory=list)
    capability_types: List[CapabilityType] = Field(default_factory=list)
    agent_types: List[str] = Field(default_factory=list)
    roles: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)

    # Filters
    status_filter: List[AgentStatus] = Field(
        default_factory=lambda: [AgentStatus.ONLINE]
    )
    min_trust_level: int = Field(default=0, ge=0, le=10)
    max_load: float = Field(default=1.0, ge=0, le=1)

    # Limits
    max_results: int = Field(default=10, ge=1, le=100)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DiscoveryResult(BaseModel):
    """Result of agent discovery."""

    query_id: str
    agents: List[AgentCard] = Field(default_factory=list)
    total_found: int = 0
    search_time_ms: float = 0.0


class ChannelConfig(BaseModel):
    """Configuration for communication channel."""

    channel_type: str = Field(default="http")  # http, websocket, grpc, kafka
    host: str = Field(default="localhost")
    port: int = Field(default=8000)

    # Connection settings
    timeout_seconds: float = Field(default=30.0)
    retry_attempts: int = Field(default=3)
    retry_delay_seconds: float = Field(default=1.0)

    # Security
    use_tls: bool = Field(default=False)
    verify_ssl: bool = Field(default=True)
    auth_token: Optional[str] = None

    # Channel-specific
    options: Dict[str, Any] = Field(default_factory=dict)


class MessageDeliveryResult(BaseModel):
    """Result of message delivery."""

    message_id: str
    success: bool
    recipient_id: Optional[str] = None
    delivered_at: Optional[datetime] = None
    acknowledged_at: Optional[datetime] = None
    error: Optional[str] = None
    latency_ms: float = 0.0
