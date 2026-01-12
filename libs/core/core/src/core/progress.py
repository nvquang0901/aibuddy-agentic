"""
Progress Tracking Utilities
Functions for tracking learning progress state
Ported from original chatUtil.py
"""
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def update_progress(
    progress: Optional[Dict[str, Any]],
    matched_idx: int,
    total: int,
    inter_type: str,
    meta_type: Optional[str] = None,
    can_complete_now: bool = True
) -> Dict[str, Any]:
    """
    Update progress object in a stateless way, fully supporting priority matching.

    - Increments attempts for the matched step.
    - Marks a step as completed based on its type and readiness.
    - Updates 'latest_index' to track the furthest point of progress, which is
      critical for the priority matching logic.
    - Recomputes the summary.

    Args:
        progress: Current progress dict or None
        matched_idx: Index of the matched interaction
        total: Total number of interactions
        inter_type: Type of interaction (e.g., "5" for conditional)
        meta_type: Meta type of interaction (optional)
        can_complete_now: Whether the step can be marked complete (for type 5)

    Returns:
        Updated progress dictionary
    """
    if not progress or "interactions" not in progress:
        progress = {
            "interactions": {str(i): {"completed": False, "attempts": 0} for i in range(total)},
            "summary": {
                "completed_count": 0,
                "total_count": total,
                "progress_percent": 0,
            },
            "latest_index": None
        }

    # Ensure the matched index exists in the progress dictionary
    if str(matched_idx) not in progress["interactions"]:
        progress["interactions"][str(matched_idx)] = {"completed": False, "attempts": 0}

    # Always increment the attempt count for the current interaction
    progress["interactions"][str(matched_idx)]["attempts"] += 1

    # --- Unified Completion Logic ---
    was_already_completed = progress["interactions"][str(matched_idx)]["completed"]
    marked_as_newly_completed = False

    # For Type 5, completion is conditional on the matching logic's approval.
    # For all other types, we can assume they complete on a successful match.
    should_complete = (inter_type == "5" and can_complete_now) or (inter_type != "5")

    if not was_already_completed and should_complete:
        progress["interactions"][str(matched_idx)]["completed"] = True
        marked_as_newly_completed = True
        logger.debug(f"update_progress: Marked interaction {matched_idx} as newly completed.")

    # --- Unified latest_index Update Logic ---
    # This is the critical part for the priority matching.
    # We only advance latest_index if a *new* step was completed *and* it's further than the current max.
    if marked_as_newly_completed:
        current_latest = progress.get("latest_index")
        if current_latest is None or matched_idx > current_latest:
            progress["latest_index"] = matched_idx
            logger.debug(f"update_progress: 'latest_index' advanced to {matched_idx}.")
        else:
            logger.debug(
                f"update_progress: Interaction {matched_idx} completed, "
                f"but 'latest_index' remains at {current_latest} as it is further."
            )
    else:
        if was_already_completed:
            logger.debug(
                f"update_progress: Interaction {matched_idx} was already complete. "
                "No change to 'latest_index'."
            )
        else:
            logger.debug(
                f"update_progress: Interaction {matched_idx} was not marked for completion. "
                "No change to 'latest_index'."
            )

    # --- Recompute Summary ---
    completed_count = sum(1 for v in progress["interactions"].values() if v["completed"])
    progress["summary"] = {
        "completed_count": completed_count,
        "total_count": total,
        "progress_percent": int(completed_count / total * 100) if total else 0
    }

    logger.debug(f"Final progress state: completed={completed_count}/{total}")
    return progress


def get_progress_summary(progress: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Get a summary of the current progress.

    Args:
        progress: Progress dictionary

    Returns:
        Summary dict with completed_count, total_count, progress_percent
    """
    if not progress or "summary" not in progress:
        return {
            "completed_count": 0,
            "total_count": 0,
            "progress_percent": 0
        }
    return progress["summary"]


def is_interaction_completed(progress: Optional[Dict[str, Any]], idx: int) -> bool:
    """
    Check if a specific interaction is completed.

    Args:
        progress: Progress dictionary
        idx: Interaction index

    Returns:
        True if completed, False otherwise
    """
    if not progress or "interactions" not in progress:
        return False

    interaction = progress["interactions"].get(str(idx), {})
    return interaction.get("completed", False)


__all__ = [
    "update_progress",
    "get_progress_summary",
    "is_interaction_completed",
]
