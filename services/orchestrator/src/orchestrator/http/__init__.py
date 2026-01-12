"""
HTTP Client Package for Orchestrator
Provides shared HTTP client with connection pooling.
"""
from .client_manager import HTTPClientManager

__all__ = ["HTTPClientManager"]
