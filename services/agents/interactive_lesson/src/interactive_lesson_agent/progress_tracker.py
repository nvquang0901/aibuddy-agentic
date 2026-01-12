"""
Progress Tracker - Manages lesson progress state.
Tracks which interaction the user is on in the lesson.
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ProgressState:
    """State of lesson progress."""
    interaction_index: int = 0
    total_interactions: int = 0
    is_complete: bool = False
    lesson_number: Optional[str] = None
    task_number: Optional[int] = None


class ProgressTracker:
    """Tracks progress through interactive lessons."""

    def __init__(self):
        """Initialize ProgressTracker."""
        # In-memory storage: {user_id}_{conversation_id} -> ProgressState
        self._progress: Dict[str, ProgressState] = {}

    def _get_key(self, user_id: str, conversation_id: str) -> str:
        """Build storage key."""
        return f"{user_id}_{conversation_id}"

    def get_progress(
        self,
        user_id: str,
        conversation_id: str
    ) -> ProgressState:
        """
        Get progress for a session.

        Args:
            user_id: User ID
            conversation_id: Conversation ID

        Returns:
            ProgressState
        """
        key = self._get_key(user_id, conversation_id)
        return self._progress.get(key, ProgressState())

    def set_progress(
        self,
        user_id: str,
        conversation_id: str,
        state: ProgressState
    ) -> None:
        """
        Set progress for a session.

        Args:
            user_id: User ID
            conversation_id: Conversation ID
            state: Progress state
        """
        key = self._get_key(user_id, conversation_id)
        self._progress[key] = state

        logger.info(
            "progress_updated",
            user_id=user_id,
            conversation_id=conversation_id,
            index=state.interaction_index,
            total=state.total_interactions
        )

    def update_progress(
        self,
        user_id: str,
        conversation_id: str,
        new_index: int
    ) -> ProgressState:
        """
        Update progress index.

        Args:
            user_id: User ID
            conversation_id: Conversation ID
            new_index: New interaction index

        Returns:
            Updated ProgressState
        """
        state = self.get_progress(user_id, conversation_id)
        state.interaction_index = new_index
        state.is_complete = new_index >= state.total_interactions

        self.set_progress(user_id, conversation_id, state)
        return state

    def reset_progress(
        self,
        user_id: str,
        conversation_id: str
    ) -> ProgressState:
        """
        Reset progress for a session.

        Args:
            user_id: User ID
            conversation_id: Conversation ID

        Returns:
            Reset ProgressState
        """
        key = self._get_key(user_id, conversation_id)
        state = ProgressState()
        self._progress[key] = state

        logger.info(
            "progress_reset",
            user_id=user_id,
            conversation_id=conversation_id
        )

        return state

    def init_progress(
        self,
        user_id: str,
        conversation_id: str,
        total_interactions: int,
        lesson_number: Optional[str] = None,
        task_number: Optional[int] = None
    ) -> ProgressState:
        """
        Initialize progress for a new lesson.

        Args:
            user_id: User ID
            conversation_id: Conversation ID
            total_interactions: Total number of interactions
            lesson_number: Lesson number
            task_number: Task number

        Returns:
            Initialized ProgressState
        """
        state = ProgressState(
            interaction_index=0,
            total_interactions=total_interactions,
            is_complete=False,
            lesson_number=lesson_number,
            task_number=task_number
        )

        self.set_progress(user_id, conversation_id, state)
        return state
