"""
Tree of Thoughts (ToT)

Multi-path exploration with branching, evaluation, and voting.
Implements various expansion strategies including BFS, DFS, Best-First,
Beam Search, and Monte Carlo Tree Search.
"""

import asyncio
import heapq
import random
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Protocol

import structlog

from .models import (
    ExpansionStrategy,
    NodeStatus,
    ThoughtNode,
    ThoughtPath,
    TreeOfThoughtsConfig,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
)

logger = structlog.get_logger()


# =============================================================================
# Protocols
# =============================================================================


class ThoughtGenerator(Protocol):
    """Protocol for generating thoughts."""

    async def generate(
        self,
        context: str,
        parent_thought: str | None,
        num_thoughts: int,
    ) -> list[str]:
        """Generate candidate thoughts."""
        ...


class ThoughtEvaluator(Protocol):
    """Protocol for evaluating thoughts."""

    async def evaluate(
        self,
        thought: str,
        context: str,
        path: list[str],
    ) -> float:
        """Evaluate a thought and return score (0-1)."""
        ...


class SolutionChecker(Protocol):
    """Protocol for checking if a thought is a solution."""

    async def is_solution(
        self,
        thought: str,
        context: str,
        path: list[str],
    ) -> tuple[bool, str | None]:
        """Check if thought is a solution. Returns (is_solution, answer)."""
        ...


# =============================================================================
# Default Implementations
# =============================================================================


class SimpleThoughtGenerator:
    """Simple thought generator using templates."""

    def __init__(self, generate_fn: Callable[[str, str | None, int], list[str]] | None = None):
        self._generate_fn = generate_fn

    async def generate(
        self,
        context: str,
        parent_thought: str | None,
        num_thoughts: int,
    ) -> list[str]:
        if self._generate_fn:
            result = self._generate_fn(context, parent_thought, num_thoughts)
            if asyncio.iscoroutine(result):
                return await result
            return result

        # Default: generate placeholder thoughts
        return [f"Thought {i+1} for: {context[:50]}..." for i in range(num_thoughts)]


class SimpleThoughtEvaluator:
    """Simple thought evaluator using heuristics."""

    def __init__(self, evaluate_fn: Callable[[str, str, list[str]], float] | None = None):
        self._evaluate_fn = evaluate_fn

    async def evaluate(
        self,
        thought: str,
        context: str,
        path: list[str],
    ) -> float:
        if self._evaluate_fn:
            result = self._evaluate_fn(thought, context, path)
            if asyncio.iscoroutine(result):
                return await result
            return result

        # Default: random score (replace with actual evaluation)
        return random.uniform(0.3, 0.9)


class SimpleSolutionChecker:
    """Simple solution checker."""

    def __init__(self, check_fn: Callable[[str, str, list[str]], tuple[bool, str | None]] | None = None):
        self._check_fn = check_fn

    async def is_solution(
        self,
        thought: str,
        context: str,
        path: list[str],
    ) -> tuple[bool, str | None]:
        if self._check_fn:
            result = self._check_fn(thought, context, path)
            if asyncio.iscoroutine(result):
                return await result
            return result

        # Default: not a solution
        return False, None


# =============================================================================
# Expansion Strategies
# =============================================================================


class ExpansionStrategyBase(ABC):
    """Base class for expansion strategies."""

    @abstractmethod
    def select_next(self, candidates: list[ThoughtNode]) -> ThoughtNode | None:
        """Select next node to expand."""
        pass

    @abstractmethod
    def add_candidates(self, nodes: list[ThoughtNode]) -> None:
        """Add new candidate nodes."""
        pass

    @abstractmethod
    def is_empty(self) -> bool:
        """Check if no more candidates."""
        pass


class BreadthFirstStrategy(ExpansionStrategyBase):
    """Breadth-first expansion strategy."""

    def __init__(self):
        self._queue: list[ThoughtNode] = []

    def select_next(self, candidates: list[ThoughtNode]) -> ThoughtNode | None:
        if not self._queue:
            return None
        return self._queue.pop(0)

    def add_candidates(self, nodes: list[ThoughtNode]) -> None:
        self._queue.extend(nodes)

    def is_empty(self) -> bool:
        return len(self._queue) == 0


class DepthFirstStrategy(ExpansionStrategyBase):
    """Depth-first expansion strategy."""

    def __init__(self):
        self._stack: list[ThoughtNode] = []

    def select_next(self, candidates: list[ThoughtNode]) -> ThoughtNode | None:
        if not self._stack:
            return None
        return self._stack.pop()

    def add_candidates(self, nodes: list[ThoughtNode]) -> None:
        self._stack.extend(reversed(nodes))

    def is_empty(self) -> bool:
        return len(self._stack) == 0


class BestFirstStrategy(ExpansionStrategyBase):
    """Best-first expansion strategy using priority queue."""

    def __init__(self):
        self._heap: list[tuple[float, str, ThoughtNode]] = []
        self._counter = 0

    def select_next(self, candidates: list[ThoughtNode]) -> ThoughtNode | None:
        if not self._heap:
            return None
        _, _, node = heapq.heappop(self._heap)
        return node

    def add_candidates(self, nodes: list[ThoughtNode]) -> None:
        for node in nodes:
            self._counter += 1
            # Negative score for max-heap behavior
            heapq.heappush(self._heap, (-node.score, str(self._counter), node))

    def is_empty(self) -> bool:
        return len(self._heap) == 0


class BeamSearchStrategy(ExpansionStrategyBase):
    """Beam search expansion strategy."""

    def __init__(self, beam_width: int = 5):
        self.beam_width = beam_width
        self._current_level: list[ThoughtNode] = []
        self._next_level: list[ThoughtNode] = []
        self._current_depth = 0

    def select_next(self, candidates: list[ThoughtNode]) -> ThoughtNode | None:
        if not self._current_level:
            if not self._next_level:
                return None
            # Move to next level, keeping only top beam_width nodes
            self._next_level.sort(key=lambda n: -n.score)
            self._current_level = self._next_level[:self.beam_width]
            self._next_level = []
            self._current_depth += 1

        if not self._current_level:
            return None
        return self._current_level.pop(0)

    def add_candidates(self, nodes: list[ThoughtNode]) -> None:
        self._next_level.extend(nodes)

    def is_empty(self) -> bool:
        return len(self._current_level) == 0 and len(self._next_level) == 0


class MonteCarloStrategy(ExpansionStrategyBase):
    """Monte Carlo Tree Search strategy."""

    def __init__(self, exploration_constant: float = 1.414):
        self.exploration_constant = exploration_constant
        self._nodes: dict[str, ThoughtNode] = {}
        self._visits: dict[str, int] = defaultdict(int)
        self._values: dict[str, float] = defaultdict(float)
        self._children: dict[str, list[str]] = defaultdict(list)
        self._parent: dict[str, str | None] = {}
        self._pending: list[ThoughtNode] = []

    def _ucb1(self, node_id: str, parent_visits: int) -> float:
        """Calculate UCB1 value."""
        if self._visits[node_id] == 0:
            return float('inf')

        exploitation = self._values[node_id] / self._visits[node_id]
        exploration = self.exploration_constant * (
            (2 * (parent_visits + 1)) ** 0.5 / (self._visits[node_id] + 1)
        ) ** 0.5
        return exploitation + exploration

    def select_next(self, candidates: list[ThoughtNode]) -> ThoughtNode | None:
        if not self._pending and not self._nodes:
            return None

        if self._pending:
            return self._pending.pop(0)

        # Select using UCB1
        best_node = None
        best_ucb = -float('inf')

        for node_id, node in self._nodes.items():
            if node.status != NodeStatus.EVALUATED:
                continue

            parent_visits = 1
            if node.parent_id and node.parent_id in self._visits:
                parent_visits = self._visits[node.parent_id]

            ucb = self._ucb1(node_id, parent_visits)
            if ucb > best_ucb:
                best_ucb = ucb
                best_node = node

        return best_node

    def add_candidates(self, nodes: list[ThoughtNode]) -> None:
        for node in nodes:
            self._nodes[node.node_id] = node
            self._pending.append(node)
            if node.parent_id:
                self._children[node.parent_id].append(node.node_id)
                self._parent[node.node_id] = node.parent_id

    def backpropagate(self, node_id: str, value: float) -> None:
        """Backpropagate value through the tree."""
        current_id = node_id
        while current_id:
            self._visits[current_id] += 1
            self._values[current_id] += value
            current_id = self._parent.get(current_id)

    def is_empty(self) -> bool:
        return len(self._pending) == 0 and all(
            n.status in [NodeStatus.PRUNED, NodeStatus.TERMINAL]
            for n in self._nodes.values()
        )


# =============================================================================
# Thought Tree
# =============================================================================


class ThoughtTree:
    """Manages the tree of thoughts."""

    def __init__(self):
        self._nodes: dict[str, ThoughtNode] = {}
        self._root_id: str | None = None
        self._paths: list[ThoughtPath] = []

    @property
    def root(self) -> ThoughtNode | None:
        if self._root_id:
            return self._nodes.get(self._root_id)
        return None

    def add_node(self, node: ThoughtNode) -> None:
        """Add a node to the tree."""
        self._nodes[node.node_id] = node
        if node.parent_id is None:
            self._root_id = node.node_id
        elif node.parent_id in self._nodes:
            parent = self._nodes[node.parent_id]
            if node.node_id not in parent.children_ids:
                parent.children_ids.append(node.node_id)

    def get_node(self, node_id: str) -> ThoughtNode | None:
        return self._nodes.get(node_id)

    def get_path_to_node(self, node_id: str) -> list[ThoughtNode]:
        """Get path from root to a node."""
        path = []
        current_id = node_id

        while current_id:
            node = self._nodes.get(current_id)
            if node:
                path.append(node)
                current_id = node.parent_id
            else:
                break

        return list(reversed(path))

    def get_children(self, node_id: str) -> list[ThoughtNode]:
        """Get children of a node."""
        node = self._nodes.get(node_id)
        if not node:
            return []
        return [self._nodes[cid] for cid in node.children_ids if cid in self._nodes]

    def prune_node(self, node_id: str) -> None:
        """Prune a node and all its descendants."""
        node = self._nodes.get(node_id)
        if not node:
            return

        node.status = NodeStatus.PRUNED
        for child_id in node.children_ids:
            self.prune_node(child_id)

    def get_all_paths(self) -> list[ThoughtPath]:
        """Get all paths to leaf nodes."""
        paths = []

        def find_leaves(node_id: str, current_path: list[ThoughtNode]):
            node = self._nodes.get(node_id)
            if not node:
                return

            current_path = current_path + [node]

            if not node.children_ids or node.status == NodeStatus.TERMINAL:
                # Leaf node
                path = ThoughtPath(
                    path_id=str(uuid.uuid4()),
                    nodes=current_path,
                    total_score=sum(n.score for n in current_path) / len(current_path),
                    is_complete=node.status == NodeStatus.TERMINAL,
                )
                paths.append(path)
            else:
                for child_id in node.children_ids:
                    find_leaves(child_id, current_path)

        if self._root_id:
            find_leaves(self._root_id, [])

        return paths

    def get_best_path(self) -> ThoughtPath | None:
        """Get the path with highest average score."""
        paths = self.get_all_paths()
        if not paths:
            return None
        return max(paths, key=lambda p: p.total_score)


# =============================================================================
# Tree of Thoughts Engine
# =============================================================================


class TreeOfThoughts:
    """
    Tree of Thoughts reasoning engine.

    Implements multi-path exploration with various expansion strategies,
    thought evaluation, and path voting.
    """

    def __init__(
        self,
        config: TreeOfThoughtsConfig | None = None,
        generator: ThoughtGenerator | None = None,
        evaluator: ThoughtEvaluator | None = None,
        solution_checker: SolutionChecker | None = None,
    ):
        self.config = config or TreeOfThoughtsConfig()
        self.generator = generator or SimpleThoughtGenerator()
        self.evaluator = evaluator or SimpleThoughtEvaluator()
        self.solution_checker = solution_checker or SimpleSolutionChecker()
        self._tree: ThoughtTree | None = None
        self._events: list[ReasoningEvent] = []
        self._strategy: ExpansionStrategyBase | None = None

    def _create_strategy(self) -> ExpansionStrategyBase:
        """Create expansion strategy based on config."""
        match self.config.expansion_strategy:
            case ExpansionStrategy.BREADTH_FIRST:
                return BreadthFirstStrategy()
            case ExpansionStrategy.DEPTH_FIRST:
                return DepthFirstStrategy()
            case ExpansionStrategy.BEST_FIRST:
                return BestFirstStrategy()
            case ExpansionStrategy.BEAM_SEARCH:
                return BeamSearchStrategy(self.config.beam_width)
            case ExpansionStrategy.MONTE_CARLO:
                return MonteCarloStrategy()
            case _:
                return BestFirstStrategy()

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.TREE_OF_THOUGHTS,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    async def solve(
        self,
        problem: str,
        initial_thoughts: list[str] | None = None,
    ) -> ReasoningResult:
        """
        Solve a problem using Tree of Thoughts.

        Args:
            problem: The problem to solve
            initial_thoughts: Optional initial thoughts to start with

        Returns:
            ReasoningResult with solution and reasoning trace
        """
        start_time = datetime.now()
        self._tree = ThoughtTree()
        self._events = []
        self._strategy = self._create_strategy()

        self._emit_event(ReasoningEventType.STARTED, {"problem": problem[:100]})

        # Create root node
        root = ThoughtNode(
            node_id=str(uuid.uuid4()),
            thought=problem,
            depth=0,
            status=NodeStatus.EVALUATED,
        )
        self._tree.add_node(root)

        # Generate initial thoughts if not provided
        if initial_thoughts is None:
            initial_thoughts = await self.generator.generate(
                problem, None, self.config.branching_factor
            )

        # Create initial nodes
        initial_nodes = []
        for thought in initial_thoughts:
            node = ThoughtNode(
                node_id=str(uuid.uuid4()),
                thought=thought,
                parent_id=root.node_id,
                depth=1,
            )
            initial_nodes.append(node)

        # Evaluate and add initial nodes
        for node in initial_nodes:
            path = [root.thought]
            score = await self.evaluator.evaluate(node.thought, problem, path)
            node.score = score
            node.status = NodeStatus.EVALUATED
            self._tree.add_node(node)

        self._strategy.add_candidates(initial_nodes)

        solution = None
        final_answer = None

        # Main exploration loop
        iterations = 0
        max_iterations = self.config.max_depth * self.config.branching_factor * 10

        while not self._strategy.is_empty() and iterations < max_iterations:
            iterations += 1

            # Select next node to expand
            current = self._strategy.select_next([])
            if current is None:
                break

            # Skip if already terminal or pruned
            if current.status in [NodeStatus.TERMINAL, NodeStatus.PRUNED]:
                continue

            # Check if this is a solution
            path_nodes = self._tree.get_path_to_node(current.node_id)
            path_thoughts = [n.thought for n in path_nodes]

            is_solution, answer = await self.solution_checker.is_solution(
                current.thought, problem, path_thoughts
            )

            if is_solution:
                current.status = NodeStatus.TERMINAL
                solution = current
                final_answer = answer
                self._emit_event(
                    ReasoningEventType.SOLUTION_FOUND,
                    {"node_id": current.node_id, "depth": current.depth}
                )
                break

            # Check depth limit
            if current.depth >= self.config.max_depth:
                current.status = NodeStatus.TERMINAL
                continue

            # Prune low-scoring nodes
            if current.score < self.config.pruning_threshold:
                self._tree.prune_node(current.node_id)
                self._emit_event(
                    ReasoningEventType.PRUNED,
                    {"node_id": current.node_id, "score": current.score}
                )
                continue

            # Expand node
            current.status = NodeStatus.EXPLORING
            new_thoughts = await self.generator.generate(
                problem, current.thought, self.config.branching_factor
            )

            new_nodes = []
            for thought in new_thoughts:
                node = ThoughtNode(
                    node_id=str(uuid.uuid4()),
                    thought=thought,
                    parent_id=current.node_id,
                    depth=current.depth + 1,
                )

                score = await self.evaluator.evaluate(
                    thought, problem, path_thoughts + [thought]
                )
                node.score = score
                node.status = NodeStatus.EVALUATED

                self._tree.add_node(node)
                new_nodes.append(node)

            self._strategy.add_candidates(new_nodes)
            current.status = NodeStatus.EVALUATED

            # Backpropagate for MCTS
            if isinstance(self._strategy, MonteCarloStrategy):
                avg_child_score = sum(n.score for n in new_nodes) / len(new_nodes) if new_nodes else 0
                self._strategy.backpropagate(current.node_id, avg_child_score)

            self._emit_event(
                ReasoningEventType.STEP_COMPLETED,
                {"node_id": current.node_id, "children_count": len(new_nodes)}
            )

        # Get best path if no solution found
        if solution is None:
            best_path = self._tree.get_best_path()
            if best_path and best_path.nodes:
                solution = best_path.nodes[-1]
                path_thoughts = [n.thought for n in best_path.nodes]
        else:
            path_nodes = self._tree.get_path_to_node(solution.node_id)
            path_thoughts = [n.thought for n in path_nodes]

        end_time = datetime.now()
        duration_ms = (end_time - start_time).total_seconds() * 1000

        self._emit_event(ReasoningEventType.COMPLETED, {"iterations": iterations})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=problem,
            solution=final_answer or (solution.thought if solution else None),
            strategy_used=ReasoningStrategy.TREE_OF_THOUGHTS,
            confidence=solution.score if solution else 0.0,
            reasoning_trace=path_thoughts if solution else [],
            events=self._events,
            metadata={
                "iterations": iterations,
                "tree_size": len(self._tree._nodes),
                "expansion_strategy": self.config.expansion_strategy.value,
            },
            duration_ms=duration_ms,
        )

    async def vote_on_paths(
        self,
        problem: str,
        num_explorations: int = 3,
    ) -> ReasoningResult:
        """
        Run multiple explorations and vote on the best solution.

        Args:
            problem: The problem to solve
            num_explorations: Number of independent explorations

        Returns:
            ReasoningResult with voted solution
        """
        start_time = datetime.now()
        results: list[ReasoningResult] = []

        for i in range(num_explorations):
            result = await self.solve(problem)
            results.append(result)

        # Vote on solutions
        solution_votes: dict[str, list[ReasoningResult]] = defaultdict(list)
        for result in results:
            if result.solution:
                solution_str = str(result.solution)
                solution_votes[solution_str].append(result)

        if not solution_votes:
            end_time = datetime.now()
            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=problem,
                solution=None,
                strategy_used=ReasoningStrategy.TREE_OF_THOUGHTS,
                confidence=0.0,
                reasoning_trace=[],
                metadata={"explorations": num_explorations, "no_solution": True},
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        # Find winning solution
        winning_solution = max(solution_votes.keys(), key=lambda s: len(solution_votes[s]))
        winning_results = solution_votes[winning_solution]

        # Aggregate confidence
        avg_confidence = sum(r.confidence for r in winning_results) / len(winning_results)
        vote_ratio = len(winning_results) / num_explorations

        # Use best trace from winning results
        best_result = max(winning_results, key=lambda r: r.confidence)

        end_time = datetime.now()

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=problem,
            solution=winning_solution,
            strategy_used=ReasoningStrategy.TREE_OF_THOUGHTS,
            confidence=avg_confidence * vote_ratio,
            reasoning_trace=best_result.reasoning_trace,
            events=best_result.events,
            metadata={
                "explorations": num_explorations,
                "vote_count": len(winning_results),
                "vote_ratio": vote_ratio,
                "all_solutions": list(solution_votes.keys()),
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def get_tree(self) -> ThoughtTree | None:
        """Get the current thought tree."""
        return self._tree

    def get_all_paths(self) -> list[ThoughtPath]:
        """Get all paths explored."""
        if self._tree:
            return self._tree.get_all_paths()
        return []


# =============================================================================
# Factory Functions
# =============================================================================


_default_tot: TreeOfThoughts | None = None


def get_tree_of_thoughts(
    config: TreeOfThoughtsConfig | None = None,
    generator: ThoughtGenerator | None = None,
    evaluator: ThoughtEvaluator | None = None,
) -> TreeOfThoughts:
    """Get or create Tree of Thoughts instance."""
    global _default_tot

    if _default_tot is None or config is not None:
        _default_tot = TreeOfThoughts(
            config=config,
            generator=generator,
            evaluator=evaluator,
        )

    return _default_tot


async def solve_with_tot(
    problem: str,
    config: TreeOfThoughtsConfig | None = None,
    generator: ThoughtGenerator | None = None,
    evaluator: ThoughtEvaluator | None = None,
) -> ReasoningResult:
    """Solve a problem using Tree of Thoughts."""
    tot = TreeOfThoughts(
        config=config,
        generator=generator,
        evaluator=evaluator,
    )
    return await tot.solve(problem)


def create_tot_with_llm(
    llm_generate: Callable[[str], list[str]],
    llm_evaluate: Callable[[str, str], float],
    config: TreeOfThoughtsConfig | None = None,
) -> TreeOfThoughts:
    """
    Create ToT with LLM-based generator and evaluator.

    Args:
        llm_generate: Function that takes prompt and returns list of thoughts
        llm_evaluate: Function that takes thought and context, returns score
        config: Optional configuration
    """
    generator = SimpleThoughtGenerator(
        lambda ctx, parent, n: llm_generate(
            f"Context: {ctx}\nPrevious thought: {parent or 'None'}\n"
            f"Generate {n} different next thoughts:"
        )
    )

    evaluator = SimpleThoughtEvaluator(
        lambda thought, ctx, path: llm_evaluate(thought, ctx)
    )

    return TreeOfThoughts(
        config=config,
        generator=generator,
        evaluator=evaluator,
    )
