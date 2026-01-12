"""Main entry point for VHNT agent service."""

import logging
import sys

import uvicorn

from agent_vhnt.config import get_config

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
    """Run the VHNT agent service."""
    config = get_config()

    logger.info(f"Starting VHNT Agent Service on {config.host}:{config.port}")
    logger.info(f"Subject: {config.subject_name} ({config.subject_code})")
    logger.info(f"Log level: {config.log_level}")

    # Set log level from config
    logging.getLogger().setLevel(config.log_level)

    # Run uvicorn server
    uvicorn.run(
        "agent_vhnt.app:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
