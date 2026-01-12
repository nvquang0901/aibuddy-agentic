"""Core data models for Resource Optimization."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
import uuid


# ============== Enums ==============

class ResourceType(str, Enum):
    """Types of system resources."""
    CPU = "cpu"
    MEMORY = "memory"
    DISK = "disk"
    NETWORK = "network"
    GPU = "gpu"


class ResourceStatus(str, Enum):
    """Resource health status."""
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class ScalingDirection(str, Enum):
    """Scaling direction."""
    UP = "up"
    DOWN = "down"
    NONE = "none"


class ScalingStrategy(str, Enum):
    """Auto-scaling strategies."""
    THRESHOLD = "threshold"
    PREDICTIVE = "predictive"
    SCHEDULE = "schedule"
    REACTIVE = "reactive"


class PoolStrategy(str, Enum):
    """Resource pool strategies."""
    FIFO = "fifo"
    LIFO = "lifo"
    ROUND_ROBIN = "round_robin"
    LEAST_USED = "least_used"


class CacheStrategy(str, Enum):
    """Cache eviction strategies."""
    LRU = "lru"
    LFU = "lfu"
    FIFO = "fifo"
    TTL = "ttl"
    RANDOM = "random"


class CacheBackend(str, Enum):
    """Cache backend types."""
    MEMORY = "memory"
    REDIS = "redis"
    MEMCACHED = "memcached"


class LoadBalanceStrategy(str, Enum):
    """Load balancing strategies."""
    ROUND_ROBIN = "round_robin"
    WEIGHTED_ROUND_ROBIN = "weighted_round_robin"
    LEAST_CONNECTIONS = "least_connections"
    LEAST_RESPONSE_TIME = "least_response_time"
    IP_HASH = "ip_hash"
    RANDOM = "random"
    WEIGHTED_RANDOM = "weighted_random"


class MetricType(str, Enum):
    """Types of metrics."""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class BatchStrategy(str, Enum):
    """Batch processing strategies."""
    FIXED_SIZE = "fixed_size"
    FIXED_TIME = "fixed_time"
    ADAPTIVE = "adaptive"
    HYBRID = "hybrid"


# ============== Resource Monitoring Models ==============

class ResourceSnapshot(BaseModel):
    """Snapshot of resource usage at a point in time."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    cpu_percent: float = 0.0
    cpu_count: int = 1
    cpu_freq_mhz: Optional[float] = None

    memory_total_mb: float = 0.0
    memory_used_mb: float = 0.0
    memory_percent: float = 0.0
    memory_available_mb: float = 0.0

    disk_total_gb: float = 0.0
    disk_used_gb: float = 0.0
    disk_percent: float = 0.0
    disk_read_mb_s: float = 0.0
    disk_write_mb_s: float = 0.0

    network_sent_mb_s: float = 0.0
    network_recv_mb_s: float = 0.0
    network_connections: int = 0

    process_count: int = 0
    thread_count: int = 0


class ResourceThreshold(BaseModel):
    """Thresholds for resource alerts."""

    resource_type: ResourceType
    warning_threshold: float = 70.0
    critical_threshold: float = 90.0

    def get_status(self, value: float) -> ResourceStatus:
        """Get status based on value."""
        if value >= self.critical_threshold:
            return ResourceStatus.CRITICAL
        elif value >= self.warning_threshold:
            return ResourceStatus.WARNING
        return ResourceStatus.HEALTHY


class ResourceAlert(BaseModel):
    """Resource usage alert."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    resource_type: ResourceType
    status: ResourceStatus
    current_value: float
    threshold_value: float
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    acknowledged: bool = False
    acknowledged_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None


# ============== Auto-Scaling Models ==============

class ScalingRule(BaseModel):
    """Rule for auto-scaling decisions."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    resource_type: ResourceType
    metric_name: str

    scale_up_threshold: float
    scale_down_threshold: float
    scale_up_amount: int = 1
    scale_down_amount: int = 1

    cooldown_seconds: int = 300
    evaluation_periods: int = 3

    min_instances: int = 1
    max_instances: int = 10

    enabled: bool = True


class ScalingDecision(BaseModel):
    """Auto-scaling decision."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    rule_id: str
    direction: ScalingDirection
    current_value: float
    threshold_value: float
    current_instances: int
    target_instances: int
    reason: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    executed: bool = False
    executed_at: Optional[datetime] = None


class ScalingConfig(BaseModel):
    """Auto-scaler configuration."""

    strategy: ScalingStrategy = ScalingStrategy.THRESHOLD
    evaluation_interval_seconds: int = 60
    cooldown_seconds: int = 300

    min_instances: int = 1
    max_instances: int = 10
    default_scale_up: int = 1
    default_scale_down: int = 1

    enable_predictive: bool = False
    prediction_window_minutes: int = 30


# ============== Resource Pool Models ==============

class PoolConfig(BaseModel):
    """Resource pool configuration."""

    name: str
    min_size: int = 1
    max_size: int = 10
    initial_size: int = 1

    strategy: PoolStrategy = PoolStrategy.FIFO

    max_idle_seconds: float = 300.0
    max_lifetime_seconds: float = 3600.0
    acquire_timeout_seconds: float = 30.0

    health_check_interval_seconds: float = 60.0
    enable_health_check: bool = True

    pre_create: bool = False


class PooledResource(BaseModel):
    """A resource in the pool."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_used_at: Optional[datetime] = None
    last_health_check: Optional[datetime] = None

    use_count: int = 0
    is_healthy: bool = True
    is_in_use: bool = False

    metadata: Dict[str, Any] = Field(default_factory=dict)


class PoolStats(BaseModel):
    """Pool statistics."""

    pool_name: str
    total_size: int = 0
    available: int = 0
    in_use: int = 0

    total_acquisitions: int = 0
    total_releases: int = 0
    total_timeouts: int = 0
    total_created: int = 0
    total_destroyed: int = 0

    avg_wait_time_ms: float = 0.0
    avg_use_time_ms: float = 0.0


# ============== Cache Models ==============

class CacheConfig(BaseModel):
    """Cache configuration."""

    backend: CacheBackend = CacheBackend.MEMORY
    strategy: CacheStrategy = CacheStrategy.LRU

    max_size: int = 10000
    default_ttl_seconds: int = 3600

    # Redis config
    redis_url: Optional[str] = None
    redis_prefix: str = "cache:"
    redis_db: int = 0

    # Memcached config
    memcached_servers: List[str] = Field(default_factory=lambda: ["localhost:11211"])

    # Performance
    enable_compression: bool = False
    compression_threshold_bytes: int = 1024

    # Stats
    enable_stats: bool = True


class CacheEntry(BaseModel):
    """Cache entry metadata."""

    key: str
    size_bytes: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    last_accessed_at: datetime = Field(default_factory=datetime.utcnow)
    access_count: int = 0

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.utcnow() > self.expires_at


class CacheStats(BaseModel):
    """Cache statistics."""

    hits: int = 0
    misses: int = 0
    sets: int = 0
    deletes: int = 0
    evictions: int = 0

    size: int = 0
    max_size: int = 0

    bytes_used: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ============== Cost Optimization Models ==============

class CostBudget(BaseModel):
    """Cost budget configuration."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str

    daily_limit_usd: Optional[float] = None
    weekly_limit_usd: Optional[float] = None
    monthly_limit_usd: Optional[float] = None

    alert_threshold_percent: float = 80.0
    hard_limit: bool = False

    current_daily_usd: float = 0.0
    current_weekly_usd: float = 0.0
    current_monthly_usd: float = 0.0

    reset_day_of_month: int = 1


class ProviderCost(BaseModel):
    """Cost information for a provider/model."""

    provider: str
    model: str

    input_cost_per_1k_tokens: float
    output_cost_per_1k_tokens: float

    # Optional additional costs
    request_cost: float = 0.0
    image_cost_per_image: float = 0.0
    embedding_cost_per_1k_tokens: float = 0.0

    # Capacity
    max_tokens_per_minute: Optional[int] = None
    max_requests_per_minute: Optional[int] = None


class CostRecord(BaseModel):
    """Record of a cost incurrence."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    provider: str
    model: str
    operation: str

    input_tokens: int = 0
    output_tokens: int = 0

    cost_usd: float

    request_id: Optional[str] = None
    user_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CostSummary(BaseModel):
    """Cost summary for a period."""

    period_start: datetime
    period_end: datetime

    total_cost_usd: float = 0.0
    total_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    by_provider: Dict[str, float] = Field(default_factory=dict)
    by_model: Dict[str, float] = Field(default_factory=dict)
    by_user: Dict[str, float] = Field(default_factory=dict)


# ============== Metrics Models ==============

class MetricDefinition(BaseModel):
    """Definition of a metric."""

    name: str
    type: MetricType
    description: str = ""
    unit: str = ""
    labels: List[str] = Field(default_factory=list)


class MetricValue(BaseModel):
    """A metric value."""

    name: str
    value: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    labels: Dict[str, str] = Field(default_factory=dict)


class MetricSeries(BaseModel):
    """Time series of metric values."""

    name: str
    labels: Dict[str, str] = Field(default_factory=dict)
    values: List[tuple] = Field(default_factory=list)  # (timestamp, value)

    def add(self, value: float, timestamp: Optional[datetime] = None):
        ts = timestamp or datetime.utcnow()
        self.values.append((ts, value))


# ============== Load Balancer Models ==============

class BackendServer(BaseModel):
    """Backend server for load balancing."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    host: str
    port: int
    weight: int = 1

    is_healthy: bool = True
    is_enabled: bool = True

    current_connections: int = 0
    total_requests: int = 0
    total_failures: int = 0

    avg_response_time_ms: float = 0.0
    last_health_check: Optional[datetime] = None

    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class LoadBalancerConfig(BaseModel):
    """Load balancer configuration."""

    strategy: LoadBalanceStrategy = LoadBalanceStrategy.ROUND_ROBIN

    health_check_enabled: bool = True
    health_check_interval_seconds: int = 30
    health_check_path: str = "/health"
    health_check_timeout_seconds: float = 5.0

    max_failures_before_unhealthy: int = 3
    min_successes_before_healthy: int = 2

    connection_timeout_seconds: float = 10.0
    request_timeout_seconds: float = 30.0

    sticky_sessions: bool = False
    sticky_session_ttl_seconds: int = 3600


class LoadBalancerStats(BaseModel):
    """Load balancer statistics."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0

    total_backends: int = 0
    healthy_backends: int = 0

    avg_response_time_ms: float = 0.0
    requests_per_second: float = 0.0

    by_backend: Dict[str, int] = Field(default_factory=dict)


# ============== Batch Optimizer Models ==============

class BatchConfig(BaseModel):
    """Batch processing configuration."""

    strategy: BatchStrategy = BatchStrategy.ADAPTIVE

    min_batch_size: int = 1
    max_batch_size: int = 100
    initial_batch_size: int = 10

    max_wait_time_seconds: float = 5.0
    target_latency_ms: float = 100.0

    # Adaptive settings
    adjustment_factor: float = 0.1
    evaluation_window_seconds: float = 60.0

    enable_compression: bool = False
    enable_deduplication: bool = False


class BatchItem(BaseModel):
    """Item in a batch."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    data: Any
    priority: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Batch(BaseModel):
    """A batch of items."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    items: List[BatchItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def size(self) -> int:
        return len(self.items)

    @property
    def is_empty(self) -> bool:
        return len(self.items) == 0


class BatchStats(BaseModel):
    """Batch processing statistics."""

    total_batches: int = 0
    total_items: int = 0

    avg_batch_size: float = 0.0
    avg_processing_time_ms: float = 0.0
    avg_wait_time_ms: float = 0.0

    current_batch_size: int = 0
    items_per_second: float = 0.0
