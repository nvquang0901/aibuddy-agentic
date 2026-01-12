"""Main entry point for TTNT agent service."""

import logging

import uvicorn

from agent_ttnt.config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    """Run the TTNT agent service."""
    config = get_config()

    logger.info(f"Starting TTNT Agent on {config.host}:{config.port}")

    uvicorn.run(
        "agent_ttnt.app:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()
