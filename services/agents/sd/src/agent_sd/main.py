"""Main entry point for SD agent service."""

import logging

import uvicorn

from agent_sd.config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    """Run the SD agent service."""
    config = get_config()

    logger.info(f"Starting SD Agent on {config.host}:{config.port}")

    uvicorn.run(
        "agent_sd.app:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()
