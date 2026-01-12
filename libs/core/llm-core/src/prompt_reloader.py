"""
Prompt Hot Reload Module
Watches prompt files for changes and invalidates cache
"""
import os
import threading
from pathlib import Path
from typing import Optional, Callable
import structlog

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler, FileModifiedEvent
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False

from .prompt_library import PromptLibrary, get_prompt_library

logger = structlog.get_logger(__name__)


class PromptFileHandler(FileSystemEventHandler if WATCHDOG_AVAILABLE else object):
    """
    File system event handler for prompt changes

    Watches for .md file modifications and invalidates cache
    """

    def __init__(
        self,
        library: PromptLibrary,
        on_reload: Optional[Callable[[str], None]] = None
    ):
        """
        Initialize handler

        Args:
            library: PromptLibrary instance to update
            on_reload: Optional callback when a file is reloaded
        """
        if WATCHDOG_AVAILABLE:
            super().__init__()
        self.library = library
        self.on_reload = on_reload

    def on_modified(self, event):
        """Handle file modification events"""
        if event.is_directory:
            return

        # Only handle .md files
        if not event.src_path.endswith(".md"):
            return

        # Get relative path
        try:
            full_path = Path(event.src_path)
            rel_path = full_path.relative_to(self.library.base_path)
            rel_path_str = str(rel_path).replace("\\", "/")

            # Invalidate cache
            self.library.invalidate_cache(rel_path_str)

            logger.info(
                "prompt_reloaded",
                path=rel_path_str,
                full_path=str(full_path)
            )

            # Call callback if provided
            if self.on_reload:
                self.on_reload(rel_path_str)

        except ValueError:
            # Path is not under base_path
            pass
        except Exception as e:
            logger.error("reload_error", error=str(e))


class PromptReloader:
    """
    Hot reload manager for prompt files

    Watches prompt directory and invalidates cache on changes
    """

    def __init__(
        self,
        library: Optional[PromptLibrary] = None,
        on_reload: Optional[Callable[[str], None]] = None
    ):
        """
        Initialize reloader

        Args:
            library: PromptLibrary instance (uses global if not provided)
            on_reload: Optional callback when a file is reloaded
        """
        if not WATCHDOG_AVAILABLE:
            logger.warning(
                "watchdog_not_available",
                message="Hot reload requires watchdog package: pip install watchdog"
            )

        self.library = library or get_prompt_library()
        self.on_reload = on_reload
        self.observer: Optional[Observer] = None
        self._running = False
        self._lock = threading.Lock()

    def start(self):
        """Start watching for file changes"""
        if not WATCHDOG_AVAILABLE:
            logger.warning("cannot_start_reloader", reason="watchdog not available")
            return

        with self._lock:
            if self._running:
                logger.warning("reloader_already_running")
                return

            self.observer = Observer()
            handler = PromptFileHandler(self.library, self.on_reload)

            watch_path = str(self.library.base_path)
            self.observer.schedule(handler, watch_path, recursive=True)

            self.observer.start()
            self._running = True

            logger.info("prompt_reloader_started", path=watch_path)

    def stop(self):
        """Stop watching for file changes"""
        with self._lock:
            if not self._running or self.observer is None:
                return

            self.observer.stop()
            self.observer.join(timeout=5)
            self.observer = None
            self._running = False

            logger.info("prompt_reloader_stopped")

    def is_running(self) -> bool:
        """Check if reloader is running"""
        return self._running

    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()
        return False


# Global reloader instance
_reloader: Optional[PromptReloader] = None


def start_hot_reload(
    on_reload: Optional[Callable[[str], None]] = None
) -> Optional[PromptReloader]:
    """
    Start global hot reload

    Args:
        on_reload: Optional callback when a file is reloaded

    Returns:
        PromptReloader instance or None if watchdog not available
    """
    global _reloader

    if not WATCHDOG_AVAILABLE:
        logger.warning("hot_reload_not_available")
        return None

    if _reloader is not None and _reloader.is_running():
        logger.warning("hot_reload_already_running")
        return _reloader

    _reloader = PromptReloader(on_reload=on_reload)
    _reloader.start()

    return _reloader


def stop_hot_reload():
    """Stop global hot reload"""
    global _reloader

    if _reloader is not None:
        _reloader.stop()
        _reloader = None


def is_hot_reload_running() -> bool:
    """Check if global hot reload is running"""
    return _reloader is not None and _reloader.is_running()
