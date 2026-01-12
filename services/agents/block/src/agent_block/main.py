"""Main entry point for Block agent service."""

import logging

import uvicorn

from agent_block.config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    """Run the Block agent service."""
    config = get_config()

    logger.info(f"Starting Block Agent on {config.host}:{config.port}")

    uvicorn.run(
        "agent_block.app:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()
