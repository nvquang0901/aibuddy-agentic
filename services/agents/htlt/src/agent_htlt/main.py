"""Main entry point for HTLT agent service."""

import logging
import sys

import uvicorn

from agent_htlt.config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Run the HTLT agent service."""
    config = get_config()

    logger.info(f"Starting HTLT Agent Service on {config.host}:{config.port}")
    logger.info(f"Subject: {config.subject_name} ({config.subject_code})")
    logger.info(f"Mode: KB-only ({config.kb_only_mode})")

    uvicorn.run(
        "agent_htlt.app:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
        reload=False,  # Set to True for development
    )


if __name__ == "__main__":
    main()
