"""
Dynamic Threshold for QA Bank
Adjusts similarity threshold based on query length
Matching aibuddy-ai logic
"""
import logging
from typing import Optional

from .config import get_config

logger = logging.getLogger(__name__)


def dynamic_threshold_qa_bank(
    query: str,
    base_threshold: Optional[float] = None,
    min_thresh: Optional[float] = None,
    max_thresh: Optional[float] = None
) -> float:
    """
    Dynamically adjusts the similarity threshold for QA bank searches
    based on query length. (Matching aibuddy-ai logic)

    Logic:
    - Short queries (<=20 words): threshold = base + 0.02 (more strict)
    - Long queries (>20 words): threshold = base - 0.02 (more lenient)

    Args:
        query: The search query
        base_threshold: Base threshold (default from config: 0.82)
        min_thresh: Minimum threshold (default from config: 0.7)
        max_thresh: Maximum threshold (default from config: 0.9)

    Returns:
        Adjusted threshold value clamped to [min_thresh, max_thresh]
    """
    config = get_config()

    # Use config values if not provided
    if base_threshold is None:
        base_threshold = config.qa_base_threshold
    if min_thresh is None:
        min_thresh = config.qa_min_threshold
    if max_thresh is None:
        max_thresh = config.qa_max_threshold

    short_query_words = config.qa_short_query_words
    adjustment_step = config.qa_adjustment_step

    # Calculate word count
    query_len = len(query.split())

    # Apply adjustment based on query length (2 categories matching aibuddy-ai)
    if query_len <= short_query_words:
        # Short queries need stricter matching
        adjusted = base_threshold + adjustment_step
    else:
        # Long queries can be more lenient
        adjusted = base_threshold - adjustment_step

    # Clamp to [min_thresh, max_thresh]
    adjusted = max(min_thresh, min(max_thresh, adjusted))

    logger.debug(
        f"Dynamic threshold: query_len={query_len}, "
        f"base={base_threshold:.2f}, adjusted={adjusted:.2f}"
    )

    return adjusted


def get_threshold_for_answer(
    answer: str,
    base_threshold: Optional[float] = None
) -> float:
    """
    Get dynamic threshold for evaluating an answer.
    Uses the same logic as query threshold but based on answer length.

    Args:
        answer: The student answer
        base_threshold: Base threshold (default from config)

    Returns:
        Adjusted threshold value
    """
    return dynamic_threshold_qa_bank(answer, base_threshold)


__all__ = [
    "dynamic_threshold_qa_bank",
    "get_threshold_for_answer",
]
