"""Episodic Memory - Past events and sessions.

Provides memory for storing sequences of events grouped into episodes.
Useful for learning from past experiences and session management.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
    MemoryStore,
)

logger = logging.getLogger(__name__)


@dataclass
class Episode:
    """An episode representing a session or event sequence.

    Episodes group related events together, such as a conversation session,
    a task execution, or a learning interaction.

    Example:
        episode = Episode(
            id="ep_123",
            title="Math tutoring session",
        )
        episode.add_event(event_item)
        episode.close(outcome="success", summary="Helped with algebra")
    """

    id: str
    title: str
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    events: List[MemoryItem] = field(default_factory=list)
    summary: Optional[str] = None
    outcome: Optional[str] = None  # success, failure, partial
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> Optional[timedelta]:
        """Get episode duration."""
        if self.end_time:
            return self.end_time - self.start_time
        return None

    @property
    def is_active(self) -> bool:
        """Check if episode is still active."""
        return self.end_time is None

    @property
    def event_count(self) -> int:
        """Get number of events in episode."""
        return len(self.events)

    def add_event(self, event: MemoryItem) -> None:
        """Add event to episode."""
        self.events.append(event)

    def close(
        self,
        outcome: str = "success",
        summary: Optional[str] = None,
    ) -> None:
        """Close the episode.

        Args:
            outcome: Episode outcome (success, failure, partial)
            summary: Optional summary of the episode
        """
        self.end_time = datetime.now()
        self.outcome = outcome
        if summary:
            self.summary = summary

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "event_count": len(self.events),
            "summary": self.summary,
            "outcome": self.outcome,
            "metadata": self.metadata,
            "duration_seconds": self.duration.total_seconds() if self.duration else None,
        }


class EpisodicMemory(Memory):
    """Episodic memory for past events and sessions.

    Stores sequences of events grouped into episodes.
    Useful for learning from past experiences.

    Features:
    - Episode management (start, end, query)
    - Event recording with types
    - Similar episode search
    - LLM-based summarization

    Example:
        memory = EpisodicMemory(agent_id="tutor")

        # Start an episode
        episode = memory.start_episode("Tutoring session")

        # Record events
        await memory.record_action("explain_concept", {"topic": "algebra"})
        await memory.record_observation("Student understood")
        await memory.record_decision("Move to exercises", "Good progress")

        # End episode
        memory.end_episode(outcome="success")

        # Find similar past episodes
        similar = await memory.find_similar_episodes("algebra tutoring")
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        store: Optional[MemoryStore] = None,
        agent_id: Optional[str] = None,
    ):
        """Initialize episodic memory.

        Args:
            config: Memory configuration
            store: Persistent storage backend
            agent_id: Agent identifier
        """
        super().__init__(config)
        self.store = store
        self.agent_id = agent_id
        self._episodes: Dict[str, Episode] = {}
        self._current_episode: Optional[Episode] = None

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.EPISODIC

    @property
    def current_episode(self) -> Optional[Episode]:
        """Get current active episode."""
        return self._current_episode

    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        event_type: str = "event",
        **kwargs,
    ) -> MemoryItem:
        """Store an event in the current episode.

        Args:
            content: Event content
            metadata: Additional metadata
            importance: Importance score
            event_type: Type of event (event, action, observation, decision)
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        item = MemoryItem(
            id=self._generate_id(),
            content=content,
            memory_type=self.memory_type,
            metadata={
                "event_type": event_type,
                "episode_id": self._current_episode.id if self._current_episode else None,
                **(metadata or {}),
            },
            importance=importance,
            agent_id=self.agent_id,
        )

        self._items[item.id] = item

        # Add to current episode
        if self._current_episode:
            self._current_episode.add_event(item)

        logger.debug(f"Stored episodic event: {item.id} (type={event_type})")
        return item

    async def retrieve(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        episode_id: Optional[str] = None,
        event_type: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        **kwargs,
    ) -> List[MemoryItem]:
        """Retrieve episodic events.

        Args:
            query: Text search query
            limit: Maximum items
            episode_id: Filter by episode
            event_type: Filter by event type
            since: Filter events after this time
            until: Filter events before this time
            **kwargs: Additional filters

        Returns:
            List of MemoryItems
        """
        candidates = list(self._items.values())

        # Filter by episode
        if episode_id:
            candidates = [
                c for c in candidates
                if c.metadata.get("episode_id") == episode_id
            ]

        # Filter by event type
        if event_type:
            candidates = [
                c for c in candidates
                if c.metadata.get("event_type") == event_type
            ]

        # Filter by time range
        if since:
            candidates = [c for c in candidates if c.created_at >= since]
        if until:
            candidates = [c for c in candidates if c.created_at <= until]

        # Filter by query
        if query:
            query_lower = query.lower()
            candidates = [
                c for c in candidates
                if query_lower in str(c.content).lower()
            ]

        # Sort by time (newest first)
        candidates.sort(key=lambda x: x.created_at, reverse=True)

        return candidates[:limit]

    async def forget(self, item_id: str) -> bool:
        """Remove an event.

        Args:
            item_id: ID of item to remove

        Returns:
            True if removed
        """
        if item_id in self._items:
            del self._items[item_id]
            return True
        return False

    # ============================================
    # Episode Management
    # ============================================

    def start_episode(
        self,
        title: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Episode:
        """Start a new episode.

        Args:
            title: Episode title
            metadata: Additional metadata

        Returns:
            The new Episode
        """
        # Close current episode if exists
        if self._current_episode:
            self.end_episode()

        episode = Episode(
            id=self._generate_id(),
            title=title,
            metadata=metadata or {},
        )

        self._episodes[episode.id] = episode
        self._current_episode = episode

        logger.info(f"Started episode: {episode.id} - {title}")
        return episode

    def end_episode(
        self,
        outcome: str = "success",
        summary: Optional[str] = None,
    ) -> Optional[Episode]:
        """End the current episode.

        Args:
            outcome: Episode outcome (success, failure, partial)
            summary: Episode summary

        Returns:
            The closed Episode or None
        """
        if not self._current_episode:
            return None

        self._current_episode.close(outcome, summary)
        episode = self._current_episode
        self._current_episode = None

        logger.info(f"Ended episode: {episode.id} - {outcome}")
        return episode

    def get_episode(self, episode_id: str) -> Optional[Episode]:
        """Get an episode by ID.

        Args:
            episode_id: Episode ID

        Returns:
            The Episode or None
        """
        return self._episodes.get(episode_id)

    async def get_episodes(
        self,
        limit: int = 10,
        outcome: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> List[Episode]:
        """Get past episodes.

        Args:
            limit: Maximum episodes
            outcome: Filter by outcome
            since: Filter episodes after this time

        Returns:
            List of Episodes
        """
        episodes = list(self._episodes.values())

        # Filter by outcome
        if outcome:
            episodes = [e for e in episodes if e.outcome == outcome]

        # Filter by time
        if since:
            episodes = [e for e in episodes if e.start_time >= since]

        # Sort by start time (newest first)
        episodes.sort(key=lambda x: x.start_time, reverse=True)

        return episodes[:limit]

    async def get_successful_episodes(self, limit: int = 10) -> List[Episode]:
        """Get successful episodes.

        Args:
            limit: Maximum episodes

        Returns:
            List of successful Episodes
        """
        return await self.get_episodes(limit=limit, outcome="success")

    async def get_failed_episodes(self, limit: int = 10) -> List[Episode]:
        """Get failed episodes.

        Args:
            limit: Maximum episodes

        Returns:
            List of failed Episodes
        """
        return await self.get_episodes(limit=limit, outcome="failure")

    async def find_similar_episodes(
        self,
        query: str,
        limit: int = 5,
    ) -> List[Episode]:
        """Find episodes similar to a query.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of similar Episodes
        """
        query_lower = query.lower()
        scored = []

        for episode in self._episodes.values():
            score = 0.0

            # Score by title match
            if query_lower in episode.title.lower():
                score += 0.5

            # Score by summary match
            if episode.summary and query_lower in episode.summary.lower():
                score += 0.3

            # Score by event content match
            for event in episode.events[:20]:  # Check first 20 events
                if query_lower in str(event.content).lower():
                    score += 0.1
                    break

            if score > 0:
                scored.append((episode, score))

        # Sort by score
        scored.sort(key=lambda x: x[1], reverse=True)

        return [e for e, _ in scored[:limit]]

    # ============================================
    # Event Recording Helpers
    # ============================================

    async def record_event(
        self,
        event_type: str,
        content: Any,
        importance: float = 0.5,
        **kwargs,
    ) -> MemoryItem:
        """Record an event in the current episode.

        Args:
            event_type: Type of event
            content: Event content
            importance: Importance score
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.store(
            content=content,
            event_type=event_type,
            importance=importance,
            **kwargs,
        )

    async def record_action(
        self,
        action: str,
        result: Any = None,
        **kwargs,
    ) -> MemoryItem:
        """Record an action event.

        Args:
            action: Action name
            result: Action result
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.record_event(
            "action",
            {"action": action, "result": result},
            **kwargs,
        )

    async def record_observation(
        self,
        observation: Any,
        **kwargs,
    ) -> MemoryItem:
        """Record an observation event.

        Args:
            observation: What was observed
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.record_event("observation", observation, **kwargs)

    async def record_decision(
        self,
        decision: str,
        reasoning: str,
        **kwargs,
    ) -> MemoryItem:
        """Record a decision event.

        Args:
            decision: The decision made
            reasoning: Why the decision was made
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.record_event(
            "decision",
            {"decision": decision, "reasoning": reasoning},
            importance=0.7,
            **kwargs,
        )

    async def record_error(
        self,
        error: str,
        context: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> MemoryItem:
        """Record an error event.

        Args:
            error: Error message
            context: Error context
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        return await self.record_event(
            "error",
            {"error": error, "context": context},
            importance=0.8,
            **kwargs,
        )

    # ============================================
    # Summarization
    # ============================================

    async def summarize_episode(
        self,
        episode_id: str,
        llm=None,
    ) -> Optional[str]:
        """Generate a summary for an episode using LLM.

        Args:
            episode_id: Episode ID
            llm: LLM client for summarization

        Returns:
            Summary string or None
        """
        episode = self._episodes.get(episode_id)
        if not episode or not llm:
            return None

        events_text = "\n".join([
            f"- [{e.metadata.get('event_type', 'event')}] {e.content}"
            for e in episode.events[:20]  # Limit events
        ])

        prompt = f"""Summarize this episode concisely:

Title: {episode.title}
Duration: {episode.duration}
Outcome: {episode.outcome}

Events:
{events_text}

Summary:"""

        try:
            result = await llm.generate([{"role": "user", "content": prompt}])
            episode.summary = result.content.strip()
            return episode.summary
        except Exception as e:
            logger.error(f"Failed to summarize episode: {e}")
            return None

    async def get_episode_events(
        self,
        episode_id: str,
        limit: int = 50,
    ) -> List[MemoryItem]:
        """Get events from a specific episode.

        Args:
            episode_id: Episode ID
            limit: Maximum events

        Returns:
            List of MemoryItems
        """
        return await self.retrieve(episode_id=episode_id, limit=limit)
