"""
Decomposition Framework

Explicit task decomposition strategies including sequential, hierarchical,
parallel, recursive, and goal-driven approaches.
"""

import asyncio
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Protocol

import structlog

from .models import (
    DecompositionConfig,
    DecompositionPlan,
    DecompositionStrategy,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
    Subtask,
    SubtaskStatus,
)

logger = structlog.get_logger()


# =============================================================================
# Protocols
# =============================================================================


class TaskDecomposer(Protocol):
    """Protocol for decomposing tasks."""

    async def decompose(
        self,
        task: str,
        context: dict[str, Any] | None,
        max_subtasks: int,
    ) -> list[Subtask]:
        """Decompose a task into subtasks."""
        ...


class SubtaskExecutor(Protocol):
    """Protocol for executing subtasks."""

    async def execute(
        self,
        subtask: Subtask,
        context: dict[str, Any] | None,
    ) -> Any:
        """Execute a subtask and return result."""
        ...


class ResultAggregator(Protocol):
    """Protocol for aggregating subtask results."""

    def aggregate(
        self,
        task: str,
        subtasks: list[Subtask],
        results: dict[str, Any],
    ) -> Any:
        """Aggregate subtask results into final answer."""
        ...


# =============================================================================
# Default Implementations
# =============================================================================


class SimpleTaskDecomposer:
    """Simple task decomposer."""

    def __init__(
        self,
        decompose_fn: Callable[[str, dict | None, int], list[Subtask]] | None = None
    ):
        self._decompose_fn = decompose_fn

    async def decompose(
        self,
        task: str,
        context: dict[str, Any] | None,
        max_subtasks: int,
    ) -> list[Subtask]:
        if self._decompose_fn:
            result = self._decompose_fn(task, context, max_subtasks)
            if asyncio.iscoroutine(result):
                return await result
            return result

        # Default: create placeholder subtasks
        return [
            Subtask(
                subtask_id=str(uuid.uuid4()),
                description=f"Subtask {i+1}: {task[:30]}...",
                priority=max_subtasks - i,
            )
            for i in range(min(3, max_subtasks))
        ]


class SimpleSubtaskExecutor:
    """Simple subtask executor."""

    def __init__(
        self,
        execute_fn: Callable[[Subtask, dict | None], Any] | None = None
    ):
        self._execute_fn = execute_fn

    async def execute(
        self,
        subtask: Subtask,
        context: dict[str, Any] | None,
    ) -> Any:
        if self._execute_fn:
            result = self._execute_fn(subtask, context)
            if asyncio.iscoroutine(result):
                return await result
            return result

        # Default: return placeholder result
        return f"Result for: {subtask.description[:30]}"


class SimpleResultAggregator:
    """Simple result aggregator."""

    def __init__(
        self,
        aggregate_fn: Callable[[str, list[Subtask], dict[str, Any]], Any] | None = None
    ):
        self._aggregate_fn = aggregate_fn

    def aggregate(
        self,
        task: str,
        subtasks: list[Subtask],
        results: dict[str, Any],
    ) -> Any:
        if self._aggregate_fn:
            return self._aggregate_fn(task, subtasks, results)

        # Default: concatenate results
        return "\n".join(f"- {results.get(s.subtask_id, 'No result')}" for s in subtasks)


# =============================================================================
# Decomposition Strategies
# =============================================================================


class DecompositionStrategyBase(ABC):
    """Base class for decomposition strategies."""

    @abstractmethod
    async def create_plan(
        self,
        task: str,
        decomposer: TaskDecomposer,
        config: DecompositionConfig,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        """Create a decomposition plan."""
        pass

    @abstractmethod
    def get_execution_order(self, plan: DecompositionPlan) -> list[list[str]]:
        """Get execution order (batches of parallel tasks)."""
        pass


class SequentialStrategy(DecompositionStrategyBase):
    """Sequential decomposition - execute subtasks one after another."""

    async def create_plan(
        self,
        task: str,
        decomposer: TaskDecomposer,
        config: DecompositionConfig,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        subtasks = await decomposer.decompose(task, context, config.max_subtasks)

        # Set sequential dependencies
        for i in range(1, len(subtasks)):
            subtasks[i].dependencies = [subtasks[i-1].subtask_id]

        execution_order = [s.subtask_id for s in subtasks]

        return DecompositionPlan(
            plan_id=str(uuid.uuid4()),
            original_task=task,
            strategy=DecompositionStrategy.SEQUENTIAL,
            subtasks=subtasks,
            execution_order=execution_order,
        )

    def get_execution_order(self, plan: DecompositionPlan) -> list[list[str]]:
        # Each subtask in its own batch (sequential)
        return [[sid] for sid in plan.execution_order]


class HierarchicalStrategy(DecompositionStrategyBase):
    """Hierarchical decomposition - decompose into tree structure."""

    def __init__(self, max_depth: int = 3):
        self.max_depth = max_depth

    async def create_plan(
        self,
        task: str,
        decomposer: TaskDecomposer,
        config: DecompositionConfig,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        all_subtasks: list[Subtask] = []
        execution_order: list[str] = []

        async def decompose_recursive(
            parent_task: str,
            parent_id: str | None,
            depth: int,
        ) -> list[Subtask]:
            if depth >= self.max_depth:
                return []

            subtasks = await decomposer.decompose(
                parent_task, context, config.max_subtasks // (depth + 1)
            )

            for subtask in subtasks:
                subtask.parent_id = parent_id
                subtask.metadata["depth"] = depth
                all_subtasks.append(subtask)

                # Recursively decompose if complex
                if subtask.estimated_complexity > config.complexity_threshold:
                    children = await decompose_recursive(
                        subtask.description,
                        subtask.subtask_id,
                        depth + 1,
                    )
                    subtask.metadata["children"] = [c.subtask_id for c in children]

            return subtasks

        await decompose_recursive(task, None, 0)

        # Build execution order (leaves first, then parents)
        def get_leaves(subtasks: list[Subtask]) -> list[str]:
            parent_ids = {s.parent_id for s in subtasks if s.parent_id}
            return [s.subtask_id for s in subtasks if s.subtask_id not in parent_ids]

        remaining = list(all_subtasks)
        while remaining:
            leaves = get_leaves(remaining)
            execution_order.extend(leaves)
            remaining = [s for s in remaining if s.subtask_id not in leaves]

        return DecompositionPlan(
            plan_id=str(uuid.uuid4()),
            original_task=task,
            strategy=DecompositionStrategy.HIERARCHICAL,
            subtasks=all_subtasks,
            execution_order=execution_order,
        )

    def get_execution_order(self, plan: DecompositionPlan) -> list[list[str]]:
        # Group by depth level
        depth_groups: dict[int, list[str]] = defaultdict(list)
        for subtask in plan.subtasks:
            depth = subtask.metadata.get("depth", 0)
            depth_groups[depth].append(subtask.subtask_id)

        # Return in reverse depth order (leaves first)
        max_depth = max(depth_groups.keys()) if depth_groups else 0
        return [depth_groups[d] for d in range(max_depth, -1, -1) if d in depth_groups]


class ParallelStrategy(DecompositionStrategyBase):
    """Parallel decomposition - execute independent subtasks together."""

    async def create_plan(
        self,
        task: str,
        decomposer: TaskDecomposer,
        config: DecompositionConfig,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        subtasks = await decomposer.decompose(task, context, config.max_subtasks)

        # All subtasks are independent (no dependencies)
        execution_order = [s.subtask_id for s in subtasks]

        return DecompositionPlan(
            plan_id=str(uuid.uuid4()),
            original_task=task,
            strategy=DecompositionStrategy.PARALLEL,
            subtasks=subtasks,
            execution_order=execution_order,
        )

    def get_execution_order(self, plan: DecompositionPlan) -> list[list[str]]:
        # All subtasks in one batch (parallel)
        return [plan.execution_order]


class RecursiveStrategy(DecompositionStrategyBase):
    """Recursive decomposition - same structure at each level."""

    def __init__(self, base_case_complexity: float = 0.2):
        self.base_case_complexity = base_case_complexity

    async def create_plan(
        self,
        task: str,
        decomposer: TaskDecomposer,
        config: DecompositionConfig,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        all_subtasks: list[Subtask] = []

        async def decompose_recursive(
            current_task: str,
            parent_id: str | None,
            depth: int,
        ) -> list[Subtask]:
            if depth >= config.max_depth:
                return []

            subtasks = await decomposer.decompose(current_task, context, 3)

            current_level = []
            for subtask in subtasks:
                subtask.parent_id = parent_id
                subtask.metadata["depth"] = depth
                all_subtasks.append(subtask)
                current_level.append(subtask)

                # Recurse if not base case
                if subtask.estimated_complexity > self.base_case_complexity:
                    await decompose_recursive(
                        subtask.description,
                        subtask.subtask_id,
                        depth + 1,
                    )

            return current_level

        await decompose_recursive(task, None, 0)

        # Execution order: depth-first
        execution_order = [s.subtask_id for s in all_subtasks]

        return DecompositionPlan(
            plan_id=str(uuid.uuid4()),
            original_task=task,
            strategy=DecompositionStrategy.RECURSIVE,
            subtasks=all_subtasks,
            execution_order=execution_order,
        )

    def get_execution_order(self, plan: DecompositionPlan) -> list[list[str]]:
        # Group siblings for parallel execution
        parent_groups: dict[str | None, list[str]] = defaultdict(list)
        for subtask in plan.subtasks:
            parent_groups[subtask.parent_id].append(subtask.subtask_id)

        # BFS order of groups
        result = []
        queue = [None]
        while queue:
            parent = queue.pop(0)
            if parent in parent_groups:
                result.append(parent_groups[parent])
                queue.extend(parent_groups[parent])

        return result


class GoalDrivenStrategy(DecompositionStrategyBase):
    """Goal-driven decomposition - work backwards from goal."""

    async def create_plan(
        self,
        task: str,
        decomposer: TaskDecomposer,
        config: DecompositionConfig,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        # First, identify the goal
        goal_subtask = Subtask(
            subtask_id=str(uuid.uuid4()),
            description=f"Achieve: {task}",
            priority=0,
            metadata={"is_goal": True},
        )

        # Decompose backwards: what do we need to achieve the goal?
        all_subtasks = [goal_subtask]

        async def find_preconditions(target: Subtask, depth: int) -> list[Subtask]:
            if depth >= config.max_depth:
                return []

            preconditions = await decomposer.decompose(
                f"Preconditions for: {target.description}",
                context,
                config.max_subtasks // (depth + 1),
            )

            for pre in preconditions:
                pre.metadata["enables"] = target.subtask_id
                pre.metadata["depth"] = depth
                target.dependencies.append(pre.subtask_id)
                all_subtasks.append(pre)

                # Find preconditions for each precondition
                await find_preconditions(pre, depth + 1)

            return preconditions

        await find_preconditions(goal_subtask, 1)

        # Execution order: preconditions before their targets
        execution_order = []
        remaining = set(s.subtask_id for s in all_subtasks)
        completed = set()

        while remaining:
            # Find subtasks with all dependencies met
            ready = [
                sid for sid in remaining
                if all(d in completed for d in next(
                    (s.dependencies for s in all_subtasks if s.subtask_id == sid), []
                ))
            ]

            if not ready:
                # Break cycles
                ready = [list(remaining)[0]]

            execution_order.extend(ready)
            completed.update(ready)
            remaining -= set(ready)

        return DecompositionPlan(
            plan_id=str(uuid.uuid4()),
            original_task=task,
            strategy=DecompositionStrategy.GOAL_DRIVEN,
            subtasks=all_subtasks,
            execution_order=execution_order,
        )

    def get_execution_order(self, plan: DecompositionPlan) -> list[list[str]]:
        # Group by dependency level
        subtask_map = {s.subtask_id: s for s in plan.subtasks}
        levels: list[list[str]] = []
        assigned = set()

        while len(assigned) < len(plan.subtasks):
            current_level = []
            for subtask in plan.subtasks:
                if subtask.subtask_id in assigned:
                    continue
                if all(d in assigned for d in subtask.dependencies):
                    current_level.append(subtask.subtask_id)

            if not current_level:
                # Handle cycles
                remaining = [s.subtask_id for s in plan.subtasks if s.subtask_id not in assigned]
                current_level = remaining[:1]

            levels.append(current_level)
            assigned.update(current_level)

        return levels


# =============================================================================
# Decomposition Engine
# =============================================================================


class DecompositionEngine:
    """
    Decomposition reasoning engine.

    Breaks down complex tasks into manageable subtasks using
    various decomposition strategies.
    """

    def __init__(
        self,
        config: DecompositionConfig | None = None,
        decomposer: TaskDecomposer | None = None,
        executor: SubtaskExecutor | None = None,
        aggregator: ResultAggregator | None = None,
    ):
        self.config = config or DecompositionConfig()
        self.decomposer = decomposer or SimpleTaskDecomposer()
        self.executor = executor or SimpleSubtaskExecutor()
        self.aggregator = aggregator or SimpleResultAggregator()
        self._events: list[ReasoningEvent] = []
        self._current_plan: DecompositionPlan | None = None

    def _create_strategy(self) -> DecompositionStrategyBase:
        """Create decomposition strategy based on config."""
        match self.config.strategy:
            case DecompositionStrategy.SEQUENTIAL:
                return SequentialStrategy()
            case DecompositionStrategy.HIERARCHICAL:
                return HierarchicalStrategy(self.config.max_depth)
            case DecompositionStrategy.PARALLEL:
                return ParallelStrategy()
            case DecompositionStrategy.RECURSIVE:
                return RecursiveStrategy()
            case DecompositionStrategy.GOAL_DRIVEN:
                return GoalDrivenStrategy()
            case _:
                return SequentialStrategy()

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.DECOMPOSITION,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    async def decompose(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> DecompositionPlan:
        """
        Decompose a task into subtasks.

        Args:
            task: The task to decompose
            context: Optional context information

        Returns:
            DecompositionPlan with subtasks
        """
        strategy = self._create_strategy()
        plan = await strategy.create_plan(task, self.decomposer, self.config, context)
        self._current_plan = plan
        return plan

    async def execute_plan(
        self,
        plan: DecompositionPlan,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Execute a decomposition plan.

        Args:
            plan: The plan to execute
            context: Optional context

        Returns:
            Dictionary of subtask results
        """
        results: dict[str, Any] = {}
        subtask_map = {s.subtask_id: s for s in plan.subtasks}
        strategy = self._create_strategy()
        execution_batches = strategy.get_execution_order(plan)

        for batch in execution_batches:
            if self.config.enable_parallel and len(batch) > 1:
                # Execute batch in parallel
                async def execute_one(sid: str) -> tuple[str, Any]:
                    subtask = subtask_map[sid]
                    subtask.status = SubtaskStatus.IN_PROGRESS

                    # Add dependency results to context
                    exec_context = dict(context or {})
                    exec_context["dependency_results"] = {
                        d: results.get(d) for d in subtask.dependencies
                    }

                    try:
                        result = await self.executor.execute(subtask, exec_context)
                        subtask.status = SubtaskStatus.COMPLETED
                        subtask.result = result
                        return sid, result
                    except Exception as e:
                        subtask.status = SubtaskStatus.FAILED
                        logger.error("subtask_failed", subtask_id=sid, error=str(e))
                        return sid, None

                batch_results = await asyncio.gather(*[execute_one(sid) for sid in batch])
                for sid, result in batch_results:
                    results[sid] = result

            else:
                # Execute sequentially
                for sid in batch:
                    subtask = subtask_map[sid]
                    subtask.status = SubtaskStatus.IN_PROGRESS

                    exec_context = dict(context or {})
                    exec_context["dependency_results"] = {
                        d: results.get(d) for d in subtask.dependencies
                    }

                    try:
                        result = await self.executor.execute(subtask, exec_context)
                        subtask.status = SubtaskStatus.COMPLETED
                        subtask.result = result
                        results[sid] = result
                    except Exception as e:
                        subtask.status = SubtaskStatus.FAILED
                        logger.error("subtask_failed", subtask_id=sid, error=str(e))
                        results[sid] = None

        return results

    async def solve(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> ReasoningResult:
        """
        Solve a task using decomposition.

        Args:
            task: The task to solve
            context: Optional context

        Returns:
            ReasoningResult with aggregated solution
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"task": task[:100]})

        # Decompose
        plan = await self.decompose(task, context)
        self._emit_event(
            ReasoningEventType.STEP_COMPLETED,
            {"action": "decomposition", "subtasks": len(plan.subtasks)}
        )

        # Execute
        results = await self.execute_plan(plan, context)

        completed = sum(1 for s in plan.subtasks if s.status == SubtaskStatus.COMPLETED)
        self._emit_event(
            ReasoningEventType.STEP_COMPLETED,
            {"action": "execution", "completed": completed, "total": len(plan.subtasks)}
        )

        # Aggregate
        final_result = self.aggregator.aggregate(task, plan.subtasks, results)

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {"success": completed == len(plan.subtasks)})

        # Build reasoning trace
        trace = [f"Decomposed into {len(plan.subtasks)} subtasks using {plan.strategy.value} strategy"]
        for subtask in plan.subtasks:
            status_icon = "✓" if subtask.status == SubtaskStatus.COMPLETED else "✗"
            trace.append(f"  {status_icon} {subtask.description[:50]}")

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=task,
            solution=final_result,
            strategy_used=ReasoningStrategy.DECOMPOSITION,
            confidence=completed / len(plan.subtasks) if plan.subtasks else 0,
            reasoning_trace=trace,
            events=self._events,
            metadata={
                "strategy": plan.strategy.value,
                "subtasks": len(plan.subtasks),
                "completed": completed,
                "plan_id": plan.plan_id,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def get_current_plan(self) -> DecompositionPlan | None:
        """Get the current decomposition plan."""
        return self._current_plan

    def visualize_plan(self, plan: DecompositionPlan) -> str:
        """Generate text visualization of plan."""
        lines = [f"Plan: {plan.plan_id}", f"Strategy: {plan.strategy.value}", ""]

        def print_subtask(subtask: Subtask, indent: int = 0) -> list[str]:
            prefix = "  " * indent
            status = subtask.status.value[0].upper()
            lines = [f"{prefix}[{status}] {subtask.description[:60]}"]

            if subtask.dependencies:
                deps = ", ".join(subtask.dependencies[:3])
                lines.append(f"{prefix}    depends on: {deps}")

            return lines

        # Group by parent
        root_subtasks = [s for s in plan.subtasks if s.parent_id is None]
        children_map: dict[str, list[Subtask]] = defaultdict(list)
        for s in plan.subtasks:
            if s.parent_id:
                children_map[s.parent_id].append(s)

        def print_tree(subtask: Subtask, indent: int) -> list[str]:
            result = print_subtask(subtask, indent)
            for child in children_map.get(subtask.subtask_id, []):
                result.extend(print_tree(child, indent + 1))
            return result

        for root in root_subtasks:
            lines.extend(print_tree(root, 0))

        return "\n".join(lines)


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: DecompositionEngine | None = None


def get_decomposition_engine(
    config: DecompositionConfig | None = None,
    decomposer: TaskDecomposer | None = None,
) -> DecompositionEngine:
    """Get or create DecompositionEngine instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = DecompositionEngine(config=config, decomposer=decomposer)

    return _default_engine


async def decompose_task(
    task: str,
    strategy: DecompositionStrategy = DecompositionStrategy.HIERARCHICAL,
    max_subtasks: int = 10,
) -> DecompositionPlan:
    """Decompose a task using specified strategy."""
    config = DecompositionConfig(strategy=strategy, max_subtasks=max_subtasks)
    engine = DecompositionEngine(config=config)
    return await engine.decompose(task)


async def solve_with_decomposition(
    task: str,
    strategy: DecompositionStrategy = DecompositionStrategy.SEQUENTIAL,
    decomposer: TaskDecomposer | None = None,
    executor: SubtaskExecutor | None = None,
) -> ReasoningResult:
    """Solve a task using decomposition."""
    config = DecompositionConfig(strategy=strategy)
    engine = DecompositionEngine(
        config=config,
        decomposer=decomposer,
        executor=executor,
    )
    return await engine.solve(task)


def create_decomposition_with_llm(
    llm_decompose: Callable[[str], list[str]],
    llm_execute: Callable[[str], str],
    config: DecompositionConfig | None = None,
) -> DecompositionEngine:
    """
    Create DecompositionEngine with LLM-based components.

    Args:
        llm_decompose: Function that takes task and returns list of subtask descriptions
        llm_execute: Function that takes subtask and returns result
        config: Optional configuration
    """
    def decompose_fn(task: str, context: dict | None, max_subtasks: int) -> list[Subtask]:
        descriptions = llm_decompose(task)[:max_subtasks]
        return [
            Subtask(
                subtask_id=str(uuid.uuid4()),
                description=desc,
                priority=len(descriptions) - i,
            )
            for i, desc in enumerate(descriptions)
        ]

    def execute_fn(subtask: Subtask, context: dict | None) -> str:
        return llm_execute(subtask.description)

    decomposer = SimpleTaskDecomposer(decompose_fn)
    executor = SimpleSubtaskExecutor(execute_fn)

    return DecompositionEngine(
        config=config,
        decomposer=decomposer,
        executor=executor,
    )
