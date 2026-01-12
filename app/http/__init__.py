"""
HTTP Client Package
Provides shared HTTP client with connection pooling.
"""
from .client_manager import HTTPClientManager, get_http_client

__all__ = [
    "HTTPClientManager",
    "get_http_client",
]
