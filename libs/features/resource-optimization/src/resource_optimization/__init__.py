"""Resource Optimization - Monitoring, scaling, pooling, caching, and cost optimization."""

from resource_optimization.models import (
    # Enums
    ResourceType,
    ResourceStatus,
    ScalingDirection,
    ScalingStrategy,
    PoolStrategy,
    CacheStrategy,
    CacheBackend,
    LoadBalanceStrategy,
    MetricType,
    BatchStrategy,
    # Resource Monitoring
    ResourceSnapshot,
    ResourceThreshold,
    ResourceAlert,
    # Auto-Scaling
    ScalingRule,
    ScalingDecision,
    ScalingConfig,
    # Resource Pool
    PoolConfig,
    PooledResource,
    PoolStats,
    # Cache
    CacheConfig,
    CacheEntry,
    CacheStats,
    # Cost
    CostBudget,
    ProviderCost,
    CostRecord,
    CostSummary,
    # Metrics
    MetricDefinition,
    MetricValue,
    MetricSeries,
    # Load Balancer
    BackendServer,
    LoadBalancerConfig,
    LoadBalancerStats,
    # Batch
    BatchConfig,
    BatchItem,
    Batch,
    BatchStats,
)

from resource_optimization.monitor import (
    ResourceMonitor,
    ProcessMonitor,
    get_resource_monitor,
    get_current_snapshot,
    get_resource_status,
)

from resource_optimization.auto_scaler import (
    MetricWindow,
    AutoScaler,
    PredictiveScaler,
    ScheduledScaler,
    get_auto_scaler,
    create_cpu_scaling_rule,
    create_memory_scaling_rule,
)

from resource_optimization.pool import (
    ResourceFactory,
    ResourcePool,
    ObjectPool,
    ThreadPool,
    BufferPool,
    register_pool,
    get_pool,
    list_pools,
    close_all_pools,
)

from resource_optimization.cache import (
    CacheBackendInterface,
    MemoryBackend,
    RedisBackend,
    MemcachedBackend,
    Cache,
    CacheDecorator,
    cached,
    MultiLevelCache,
    get_cache,
    cache_get,
    cache_set,
)

from resource_optimization.cost_optimizer import (
    CostTracker,
    BudgetManager,
    CostAwareRouter,
    CostOptimizer,
    get_cost_optimizer,
    DEFAULT_PRICING,
)

from resource_optimization.metrics import (
    MetricBackend,
    InMemoryBackend,
    PrometheusBackend,
    OpenTelemetryBackend,
    MetricsAggregator,
    StandardMetrics,
    create_standard_metrics,
    get_metrics,
    counter,
    gauge,
    histogram,
    timer,
)

from resource_optimization.load_balancer import (
    LoadBalanceAlgorithm,
    RoundRobinAlgorithm,
    WeightedRoundRobinAlgorithm,
    LeastConnectionsAlgorithm,
    LeastResponseTimeAlgorithm,
    IPHashAlgorithm,
    RandomAlgorithm,
    WeightedRandomAlgorithm,
    LoadBalancer,
    ServiceDiscovery,
    get_load_balancer,
)

from resource_optimization.batch_optimizer import (
    BatchCollector,
    BatchProcessor,
    WindowedBatcher,
    PriorityBatcher,
    get_batch_collector,
)

__all__ = [
    # Enums
    "ResourceType",
    "ResourceStatus",
    "ScalingDirection",
    "ScalingStrategy",
    "PoolStrategy",
    "CacheStrategy",
    "CacheBackend",
    "LoadBalanceStrategy",
    "MetricType",
    "BatchStrategy",
    # Resource Monitoring Models
    "ResourceSnapshot",
    "ResourceThreshold",
    "ResourceAlert",
    # Auto-Scaling Models
    "ScalingRule",
    "ScalingDecision",
    "ScalingConfig",
    # Pool Models
    "PoolConfig",
    "PooledResource",
    "PoolStats",
    # Cache Models
    "CacheConfig",
    "CacheEntry",
    "CacheStats",
    # Cost Models
    "CostBudget",
    "ProviderCost",
    "CostRecord",
    "CostSummary",
    # Metrics Models
    "MetricDefinition",
    "MetricValue",
    "MetricSeries",
    # Load Balancer Models
    "BackendServer",
    "LoadBalancerConfig",
    "LoadBalancerStats",
    # Batch Models
    "BatchConfig",
    "BatchItem",
    "Batch",
    "BatchStats",
    # Resource Monitor
    "ResourceMonitor",
    "ProcessMonitor",
    "get_resource_monitor",
    "get_current_snapshot",
    "get_resource_status",
    # Auto-Scaler
    "MetricWindow",
    "AutoScaler",
    "PredictiveScaler",
    "ScheduledScaler",
    "get_auto_scaler",
    "create_cpu_scaling_rule",
    "create_memory_scaling_rule",
    # Resource Pool
    "ResourceFactory",
    "ResourcePool",
    "ObjectPool",
    "ThreadPool",
    "BufferPool",
    "register_pool",
    "get_pool",
    "list_pools",
    "close_all_pools",
    # Cache
    "CacheBackendInterface",
    "MemoryBackend",
    "RedisBackend",
    "MemcachedBackend",
    "Cache",
    "CacheDecorator",
    "cached",
    "MultiLevelCache",
    "get_cache",
    "cache_get",
    "cache_set",
    # Cost Optimizer
    "CostTracker",
    "BudgetManager",
    "CostAwareRouter",
    "CostOptimizer",
    "get_cost_optimizer",
    "DEFAULT_PRICING",
    # Metrics
    "MetricBackend",
    "InMemoryBackend",
    "PrometheusBackend",
    "OpenTelemetryBackend",
    "MetricsAggregator",
    "StandardMetrics",
    "create_standard_metrics",
    "get_metrics",
    "counter",
    "gauge",
    "histogram",
    "timer",
    # Load Balancer
    "LoadBalanceAlgorithm",
    "RoundRobinAlgorithm",
    "WeightedRoundRobinAlgorithm",
    "LeastConnectionsAlgorithm",
    "LeastResponseTimeAlgorithm",
    "IPHashAlgorithm",
    "RandomAlgorithm",
    "WeightedRandomAlgorithm",
    "LoadBalancer",
    "ServiceDiscovery",
    "get_load_balancer",
    # Batch Optimizer
    "BatchCollector",
    "BatchProcessor",
    "WindowedBatcher",
    "PriorityBatcher",
    "get_batch_collector",
]

__version__ = "0.1.0"
