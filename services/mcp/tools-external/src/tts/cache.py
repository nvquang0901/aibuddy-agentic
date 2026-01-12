"""
Response Cache for TTS
Redis-based caching with file fallback for common responses
"""
import hashlib
import json
import os
from typing import Dict, Optional, Any
import structlog

try:
    from resource_optimization.cache import Cache, CacheConfig, CacheBackend
    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False

from ..config import TTSConfig, get_tts_config

logger = structlog.get_logger(__name__)


class ResponseCache:
    """
    Caches TTS responses using Redis or in-memory cache.

    Features:
    - Redis backend with TTL (default 24h)
    - Fallback to in-memory cache if Redis unavailable
    - Text normalization for better cache hits
    - Backward compatible with file-based cache for pre-recorded responses
    """

    def __init__(self, config: Optional[TTSConfig] = None):
        """
        Initialize ResponseCache

        Args:
            config: TTSConfig instance
        """
        self.config = config or get_tts_config()
        self._cache: Optional[Any] = None
        self._file_cache: Dict[str, str] = {}
        self._initialized = False

    async def initialize(self):
        """Initialize cache backend"""
        if self._initialized:
            return

        # Load file-based cache for pre-recorded responses
        self._load_file_cache()

        # Initialize Redis/Memory cache
        if not CACHE_AVAILABLE or not self.config.enable_cache:
            logger.info("tts_cache_disabled")
            self._initialized = True
            return

        try:
            cache_config = CacheConfig(
                backend=CacheBackend.REDIS if self.config.redis_url else CacheBackend.MEMORY,
                default_ttl_seconds=self.config.cache_ttl,
                redis_url=self.config.redis_url,
                redis_prefix="tts:",
                max_size=10000,
            )
            self._cache = Cache(cache_config)
            await self._cache.initialize()
            logger.info(
                "tts_cache_initialized",
                backend=cache_config.backend.value,
                ttl=self.config.cache_ttl
            )
        except Exception as e:
            logger.warning("tts_cache_init_failed", error=str(e))
            self._cache = None

        self._initialized = True

    def _load_file_cache(self):
        """Load pre-recorded responses from JSON file"""
        if not os.path.exists(self.config.cache_path):
            logger.debug("tts_file_cache_not_found", path=self.config.cache_path)
            return

        try:
            with open(self.config.cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Normalize keys to lowercase for matching
            self._file_cache = {
                self._normalize_text(k): v
                for k, v in data.items()
            }

            logger.info("tts_file_cache_loaded", entries=len(self._file_cache))
        except Exception as e:
            logger.error("tts_file_cache_load_failed", error=str(e))

    def _normalize_text(self, text: str) -> str:
        """Normalize text for cache lookup"""
        # Lowercase, strip whitespace, remove extra spaces
        normalized = text.lower().strip()
        normalized = ' '.join(normalized.split())
        return normalized

    def _cache_key(self, text: str) -> str:
        """Generate cache key from text hash"""
        normalized = self._normalize_text(text)
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    async def get(self, text: str) -> Optional[str]:
        """
        Get cached audio path for text

        Args:
            text: Text to look up

        Returns:
            Audio file path if cached, None otherwise
        """
        if not self._initialized:
            await self.initialize()

        normalized = self._normalize_text(text)

        # Check file cache first (pre-recorded responses)
        if normalized in self._file_cache:
            audio_path = self._file_cache[normalized]
            if os.path.exists(audio_path):
                logger.debug("tts_file_cache_hit", text=text[:30])
                return audio_path
            else:
                logger.warning("tts_cached_file_missing", path=audio_path)

        # Check Redis/Memory cache
        if self._cache:
            cache_key = self._cache_key(text)
            cached_path = await self._cache.get(cache_key)
            if cached_path and os.path.exists(cached_path):
                logger.debug("tts_cache_hit", text=text[:30])
                return cached_path

        return None

    async def set(self, text: str, audio_path: str):
        """
        Add entry to cache

        Args:
            text: Text key
            audio_path: Path to audio file
        """
        if not self._initialized:
            await self.initialize()

        if not self._cache:
            return

        cache_key = self._cache_key(text)
        await self._cache.set(cache_key, audio_path)
        logger.debug("tts_cached", text=text[:30])

    async def exists(self, text: str) -> bool:
        """
        Check if text is cached

        Args:
            text: Text to check

        Returns:
            True if cached and file exists
        """
        return await self.get(text) is not None

    def get_sync(self, text: str) -> Optional[str]:
        """
        Synchronous get for backward compatibility.
        Only checks file cache.

        Args:
            text: Text to look up

        Returns:
            Audio file path if in file cache, None otherwise
        """
        if not self._file_cache:
            self._load_file_cache()

        normalized = self._normalize_text(text)
        audio_path = self._file_cache.get(normalized)

        if audio_path and os.path.exists(audio_path):
            logger.debug("tts_file_cache_hit", text=text[:30])
            return audio_path

        return None

    async def clear(self):
        """Clear Redis/Memory cache (not file cache)"""
        if self._cache:
            await self._cache.clear()
            logger.info("tts_cache_cleared")

    def get_file_cache(self) -> Dict[str, str]:
        """Get all file cache entries"""
        return dict(self._file_cache)

    def size(self) -> int:
        """Get number of file cache entries"""
        return len(self._file_cache)


# Global cache instance
_cache: Optional[ResponseCache] = None


async def get_response_cache(config: Optional[TTSConfig] = None) -> ResponseCache:
    """Get or create global ResponseCache instance"""
    global _cache
    if _cache is None:
        _cache = ResponseCache(config)
        await _cache.initialize()
    return _cache


def get_response_cache_sync(config: Optional[TTSConfig] = None) -> ResponseCache:
    """Get or create global ResponseCache instance (sync, for backward compat)"""
    global _cache
    if _cache is None:
        _cache = ResponseCache(config)
        # Only load file cache synchronously
        _cache._load_file_cache()
    return _cache


async def reset_response_cache() -> None:
    """Reset the global TTS response cache for test isolation."""
    global _cache
    if _cache is not None:
        await _cache.clear()
        _cache = None
