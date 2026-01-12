"""
Opik LLM Tracer
Integration with Opik for LLM-specific tracing
Ported from original opik_config.py
"""
import logging
from typing import Callable, Any

from .config import get_telemetry_config

logger = logging.getLogger(__name__)

# Track decorator - will be set to real or dummy based on config
track: Callable = None


def dummy_track(*args, **kwargs) -> Callable:
    """
    Fallback decorator when Opik is disabled or fails.
    Simply returns the function unchanged.
    """
    def decorator(func: Callable) -> Callable:
        return func

    # Handle both @dummy_track and @dummy_track()
    if len(args) == 1 and callable(args[0]):
        return args[0]
    return decorator


def setup_opik() -> Callable:
    """
    Configure Opik - runs once at app startup.
    Returns the track decorator (real or dummy).
    """
    global track

    config = get_telemetry_config()

    if not config.use_opik:
        logger.info("[Opik] Tracking disabled via USE_OPIK=false")
        track = dummy_track
        return dummy_track

    try:
        if not config.opik_api_key:
            raise ValueError("OPIK_API_KEY is missing")

        # Import opik only when needed
        from opik import configure, track as opik_track

        configure(
            api_key=config.opik_api_key,
            workspace=config.opik_workspace,
        )

        logger.info(f"[Opik] Tracking enabled | Workspace: {config.opik_workspace}")
        track = opik_track
        return opik_track

    except ImportError:
        logger.warning("[Opik] opik package not installed, using dummy tracker")
        track = dummy_track
        return dummy_track

    except Exception as e:
        logger.error(f"[Opik] Tracking initialization failed: {e}")
        track = dummy_track
        return dummy_track


# Initialize with dummy by default, setup_opik() will override
track = dummy_track
