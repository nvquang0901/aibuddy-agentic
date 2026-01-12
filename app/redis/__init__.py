"""
Redis Pool Package
Provides shared Redis connection pool for improved performance.
"""
from .pool_manager import RedisPoolManager, get_redis_client

__all__ = [
    "RedisPoolManager",
    "get_redis_client",
]
