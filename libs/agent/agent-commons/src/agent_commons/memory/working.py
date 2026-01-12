"""Working Memory - Current task state and variables.

Provides memory for maintaining current execution context:
- Task tracking with goals and steps
- Variable storage for intermediate results
- Scratchpad for agent reasoning
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from agent_commons.memory.base import (
    Memory,
    MemoryItem,
    MemoryType,
    MemoryConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class TaskState:
    """Represents current task being worked on.

    Supports nested tasks via task stack, with variables
    and result tracking per task.
    """

    task_id: str
    goal: str
    status: str = "pending"  # pending, in_progress, completed, failed
    current_step: int = 0
    total_steps: int = 0
    steps: List[str] = field(default_factory=list)
    variables: Dict[str, Any] = field(default_factory=dict)
    results: List[Any] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return self.status == "completed"

    @property
    def is_failed(self) -> bool:
        return self.status == "failed"

    @property
    def is_active(self) -> bool:
        return self.status == "in_progress"

    def start(self) -> None:
        """Mark task as started."""
        self.status = "in_progress"
        self.started_at = datetime.now()

    def complete(self, result: Any = None) -> None:
        """Mark task as completed."""
        self.status = "completed"
        self.completed_at = datetime.now()
        if result is not None:
            self.results.append(result)

    def fail(self, error: str) -> None:
        """Mark task as failed."""
        self.status = "failed"
        self.completed_at = datetime.now()
        self.errors.append(error)

    def advance(self) -> int:
        """Advance to next step."""
        self.current_step += 1
        return self.current_step

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "steps": self.steps,
            "current_step": self.current_step,
            "total_steps": self.total_steps or len(self.steps),
            "status": self.status,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "results_count": len(self.results),
            "errors_count": len(self.errors),
            "metadata": self.metadata,
        }


class WorkingMemory(Memory):
    """Working memory for current task state and variables.

    Stores the current execution context including:
    - Variables for intermediate computation results
    - Task stack for nested task tracking
    - Scratchpad for agent reasoning with timestamps

    Example:
        memory = WorkingMemory(agent_id="agent-sd")

        # Set variables
        memory.set("user_query", "What is photosynthesis?")
        memory.set("kb_results", [...])

        # Track task with nesting
        memory.start_task("Answer user question", steps=["Search KB", "Generate response"])
        memory.push_task("Search knowledge base")  # Nested task
        memory.complete_task()  # Complete nested
        memory.advance_step()
        memory.complete_task()  # Complete main

        # Snapshot and restore
        snapshot = memory.snapshot()
        memory.restore(snapshot)
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        agent_id: Optional[str] = None,
    ):
        """Initialize working memory.

        Args:
            config: Memory configuration
            agent_id: Agent identifier
        """
        super().__init__(config)
        self.agent_id = agent_id
        self._variables: Dict[str, Any] = {}
        self._scratchpad: List[Dict[str, Any]] = []  # Now with timestamps
        self._task_stack: List[TaskState] = []  # Support nested tasks
        self._task_counter: int = 0

    @property
    def current_task(self) -> Optional[TaskState]:
        """Get current (top of stack) task."""
        return self._task_stack[-1] if self._task_stack else None

    @property
    def task_depth(self) -> int:
        """Get current task nesting depth."""
        return len(self._task_stack)

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.WORKING

    async def store(
        self,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5,
        key: Optional[str] = None,
        **kwargs,
    ) -> MemoryItem:
        """Store a working memory item.

        Args:
            content: Content to store
            metadata: Additional metadata
            importance: Importance score
            key: Optional key for variable storage
            **kwargs: Additional arguments

        Returns:
            The stored MemoryItem
        """
        item = MemoryItem(
            id=self._generate_id(),
            content=content,
            memory_type=self.memory_type,
            metadata=metadata or {},
            importance=importance,
            agent_id=self.agent_id,
        )

        self._items[item.id] = item

        # Also store as variable if key provided
        if key:
            self._variables[key] = content

        logger.debug(f"Stored working memory: {item.id}")
        return item

    async def retrieve(
        self,
        query: Optional[str] = None,
        limit: int = 10,
        **kwargs,
    ) -> List[MemoryItem]:
        """Retrieve working memory items.

        Args:
            query: Optional search query
            limit: Maximum items to return
            **kwargs: Additional filters

        Returns:
            List of MemoryItems
        """
        items = list(self._items.values())

        if query:
            query_lower = query.lower()
            items = [
                item for item in items
                if query_lower in str(item.content).lower()
            ]

        # Sort by importance
        items.sort(key=lambda x: x.importance, reverse=True)

        return items[:limit]

    async def forget(self, item_id: str) -> bool:
        """Remove a working memory item.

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
    # Variable Methods
    # ============================================

    def set(self, key: str, value: Any) -> None:
        """Set a variable.

        Args:
            key: Variable name
            value: Variable value
        """
        self._variables[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get a variable.

        Args:
            key: Variable name
            default: Default value

        Returns:
            Variable value or default
        """
        return self._variables.get(key, default)

    def delete(self, key: str) -> bool:
        """Delete a variable.

        Args:
            key: Variable name

        Returns:
            True if deleted
        """
        if key in self._variables:
            del self._variables[key]
            return True
        return False

    def get_all_variables(self) -> Dict[str, Any]:
        """Get all variables."""
        return self._variables.copy()

    def clear_variables(self) -> None:
        """Clear all variables."""
        self._variables.clear()

    # ============================================
    # Task Methods
    # ============================================

    def _generate_task_id(self) -> str:
        """Generate unique task ID."""
        self._task_counter += 1
        return f"task_{self._task_counter}_{datetime.now().strftime('%H%M%S')}"

    def start_task(
        self,
        goal: str,
        steps: Optional[List[str]] = None,
        **metadata,
    ) -> TaskState:
        """Start a new root task (clears existing stack).

        Args:
            goal: Task goal description
            steps: Optional list of steps
            **metadata: Additional task metadata

        Returns:
            The TaskState
        """
        # Clear existing stack for new root task
        self._task_stack.clear()

        task = TaskState(
            task_id=self._generate_task_id(),
            goal=goal,
            steps=steps or [],
            total_steps=len(steps) if steps else 0,
            metadata=metadata,
        )
        task.start()
        self._task_stack.append(task)
        logger.debug(f"Started task: {goal} (id={task.task_id})")
        return task

    def push_task(
        self,
        goal: str,
        steps: Optional[List[str]] = None,
        **metadata,
    ) -> TaskState:
        """Push a nested subtask onto the stack.

        Args:
            goal: Subtask goal description
            steps: Optional list of steps
            **metadata: Additional task metadata

        Returns:
            The new TaskState
        """
        parent_id = self.current_task.task_id if self.current_task else None

        task = TaskState(
            task_id=self._generate_task_id(),
            goal=goal,
            steps=steps or [],
            total_steps=len(steps) if steps else 0,
            metadata={
                "parent_task_id": parent_id,
                **metadata,
            },
        )
        task.start()
        self._task_stack.append(task)
        logger.debug(f"Pushed subtask: {goal} (depth={self.task_depth})")
        return task

    def pop_task(self) -> Optional[TaskState]:
        """Pop the current task from stack without completing.

        Returns:
            The popped TaskState or None
        """
        if self._task_stack:
            task = self._task_stack.pop()
            logger.debug(f"Popped task: {task.goal}")
            return task
        return None

    def advance_step(self) -> Optional[int]:
        """Advance current task to next step.

        Returns:
            New step index or None if no task
        """
        if self.current_task:
            return self.current_task.advance()
        return None

    def complete_task(self, result: Any = None) -> Optional[TaskState]:
        """Complete current task and pop from stack.

        Args:
            result: Optional task result

        Returns:
            The completed TaskState
        """
        if not self._task_stack:
            return None

        task = self._task_stack.pop()
        task.complete(result)
        logger.debug(f"Completed task: {task.goal} (id={task.task_id})")
        return task

    def fail_task(self, error: str) -> Optional[TaskState]:
        """Mark current task as failed and pop from stack.

        Args:
            error: Error message

        Returns:
            The failed TaskState
        """
        if not self._task_stack:
            return None

        task = self._task_stack.pop()
        task.fail(error)
        logger.debug(f"Failed task: {task.goal} - {error}")
        return task

    def get_task_state(self) -> Optional[Dict[str, Any]]:
        """Get current task state as dict."""
        if self.current_task:
            return self.current_task.to_dict()
        return None

    def get_task_stack(self) -> List[Dict[str, Any]]:
        """Get full task stack as list of dicts."""
        return [task.to_dict() for task in self._task_stack]

    def set_task_variable(self, key: str, value: Any) -> bool:
        """Set a variable on current task.

        Args:
            key: Variable name
            value: Variable value

        Returns:
            True if set, False if no current task
        """
        if self.current_task:
            self.current_task.variables[key] = value
            return True
        return False

    def get_task_variable(self, key: str, default: Any = None) -> Any:
        """Get a variable from current task.

        Args:
            key: Variable name
            default: Default value

        Returns:
            Variable value or default
        """
        if self.current_task:
            return self.current_task.variables.get(key, default)
        return default

    def add_task_result(self, result: Any) -> bool:
        """Add a result to current task.

        Args:
            result: Result to add

        Returns:
            True if added
        """
        if self.current_task:
            self.current_task.results.append(result)
            return True
        return False

    def add_task_error(self, error: str) -> bool:
        """Add an error to current task (without failing).

        Args:
            error: Error message

        Returns:
            True if added
        """
        if self.current_task:
            self.current_task.errors.append(error)
            return True
        return False

    # ============================================
    # Scratchpad Methods
    # ============================================

    def add_to_scratchpad(self, thought: str) -> None:
        """Add a thought to scratchpad with timestamp.

        Args:
            thought: Thought or reasoning step
        """
        entry = {
            "thought": thought,
            "timestamp": datetime.now().isoformat(),
            "task_id": self.current_task.task_id if self.current_task else None,
        }
        self._scratchpad.append(entry)

    def add_note(self, note: str, category: str = "general") -> None:
        """Add a categorized note to scratchpad.

        Args:
            note: Note content
            category: Note category (general, observation, decision, etc.)
        """
        entry = {
            "thought": note,
            "category": category,
            "timestamp": datetime.now().isoformat(),
            "task_id": self.current_task.task_id if self.current_task else None,
        }
        self._scratchpad.append(entry)

    def get_scratchpad(self) -> List[Dict[str, Any]]:
        """Get all scratchpad entries with metadata."""
        return self._scratchpad.copy()

    def get_scratchpad_text(self) -> List[str]:
        """Get scratchpad as plain text list (backwards compatible)."""
        return [entry.get("thought", str(entry)) for entry in self._scratchpad]

    def get_scratchpad_by_task(self, task_id: str) -> List[Dict[str, Any]]:
        """Get scratchpad entries for a specific task.

        Args:
            task_id: Task ID to filter by

        Returns:
            List of matching entries
        """
        return [
            entry for entry in self._scratchpad
            if entry.get("task_id") == task_id
        ]

    def clear_scratchpad(self) -> None:
        """Clear scratchpad."""
        self._scratchpad.clear()

    # ============================================
    # Snapshot and Restore
    # ============================================

    def snapshot(self) -> Dict[str, Any]:
        """Get a snapshot of working memory state.

        Returns:
            Dict with current state that can be used to restore
        """
        return {
            "variables": self._variables.copy(),
            "task_stack": [task.to_dict() for task in self._task_stack],
            "task_stack_depth": len(self._task_stack),
            "current_task": self.current_task.to_dict() if self.current_task else None,
            "scratchpad": self._scratchpad.copy(),
            "task_counter": self._task_counter,
            "item_count": len(self._items),
            "agent_id": self.agent_id,
            "timestamp": datetime.now().isoformat(),
        }

    def restore(self, snapshot: Dict[str, Any]) -> bool:
        """Restore working memory from a snapshot.

        Args:
            snapshot: Snapshot dict from snapshot() method

        Returns:
            True if restored successfully
        """
        try:
            # Restore variables
            self._variables = snapshot.get("variables", {}).copy()

            # Restore scratchpad
            self._scratchpad = snapshot.get("scratchpad", []).copy()

            # Restore task counter
            self._task_counter = snapshot.get("task_counter", 0)

            # Restore task stack
            self._task_stack.clear()
            for task_dict in snapshot.get("task_stack", []):
                task = TaskState(
                    task_id=task_dict["task_id"],
                    goal=task_dict["goal"],
                    status=task_dict.get("status", "pending"),
                    current_step=task_dict.get("current_step", 0),
                    total_steps=task_dict.get("total_steps", 0),
                    steps=task_dict.get("steps", []),
                    variables=task_dict.get("variables", {}),
                    results=task_dict.get("results", []),
                    errors=task_dict.get("errors", []),
                    metadata=task_dict.get("metadata", {}),
                )
                if task_dict.get("started_at"):
                    task.started_at = datetime.fromisoformat(task_dict["started_at"])
                if task_dict.get("completed_at"):
                    task.completed_at = datetime.fromisoformat(task_dict["completed_at"])
                self._task_stack.append(task)

            logger.debug(f"Restored working memory: {len(self._task_stack)} tasks, {len(self._variables)} variables")
            return True

        except Exception as e:
            logger.error(f"Failed to restore working memory: {e}")
            return False

    async def clear(self) -> int:
        """Clear all working memory."""
        count = await super().clear()
        self._variables.clear()
        self._scratchpad.clear()
        self._task_stack.clear()
        self._task_counter = 0
        return count
