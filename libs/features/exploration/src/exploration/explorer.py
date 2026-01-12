"""
Autonomous Explorer Module

Curiosity-driven exploration, reward mechanisms, and state space search.
"""

import asyncio
import math
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import structlog

from .models import (
    Action,
    ExplorationPath,
    ExplorationStrategy,
    State,
    StateType,
    Transition,
)

logger = structlog.get_logger()


# ============================================================
# State Space
# ============================================================


class StateSpace:
    """Manages the state space for exploration."""

    def __init__(self):
        self._states: dict[str, State] = {}
        self._transitions: dict[str, list[Transition]] = defaultdict(list)
        self._actions: dict[str, Action] = {}

    def add_state(self, state: State) -> None:
        """Add a state to the space."""
        self._states[state.state_id] = state

    def get_state(self, state_id: str) -> State | None:
        """Get a state by ID."""
        return self._states.get(state_id)

    def add_action(self, action: Action) -> None:
        """Add an action."""
        self._actions[action.action_id] = action

    def get_action(self, action_id: str) -> Action | None:
        """Get an action by ID."""
        return self._actions.get(action_id)

    def record_transition(
        self,
        from_state_id: str,
        action_id: str,
        to_state_id: str,
        reward: float = 0.0,
    ) -> Transition:
        """Record a state transition."""
        transition = Transition(
            from_state_id=from_state_id,
            action_id=action_id,
            to_state_id=to_state_id,
            reward=reward,
        )

        # Update counts
        existing = None
        for t in self._transitions[from_state_id]:
            if t.action_id == action_id and t.to_state_id == to_state_id:
                existing = t
                break

        if existing:
            existing.count += 1
            existing.reward = (existing.reward * (existing.count - 1) + reward) / existing.count
        else:
            transition.count = 1
            self._transitions[from_state_id].append(transition)

        return transition

    def get_transitions(self, from_state_id: str) -> list[Transition]:
        """Get all transitions from a state."""
        return self._transitions.get(from_state_id, [])

    def get_available_actions(self, state_id: str) -> list[Action]:
        """Get available actions from a state."""
        transitions = self.get_transitions(state_id)
        action_ids = set(t.action_id for t in transitions)
        return [self._actions[aid] for aid in action_ids if aid in self._actions]

    def get_all_states(self) -> list[State]:
        """Get all states."""
        return list(self._states.values())

    def get_all_actions(self) -> list[Action]:
        """Get all actions."""
        return list(self._actions.values())

    def state_count(self) -> int:
        """Get number of states."""
        return len(self._states)

    def transition_count(self) -> int:
        """Get number of transitions."""
        return sum(len(t) for t in self._transitions.values())


# ============================================================
# Exploration Strategies
# ============================================================


class ExplorationStrategyBase(ABC):
    """Abstract base class for exploration strategies."""

    strategy_type: ExplorationStrategy

    @abstractmethod
    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        """Select an action from available options."""
        pass

    @abstractmethod
    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        """Update strategy based on feedback."""
        pass


class RandomStrategy(ExplorationStrategyBase):
    """Random action selection."""

    strategy_type = ExplorationStrategy.RANDOM

    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        if not available_actions:
            return None
        return random.choice(available_actions)

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        pass  # Random strategy doesn't learn


class EpsilonGreedyStrategy(ExplorationStrategyBase):
    """Epsilon-greedy action selection."""

    strategy_type = ExplorationStrategy.EPSILON_GREEDY

    def __init__(self, epsilon: float = 0.1, decay: float = 0.99):
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.decay = decay
        self._q_values: dict[tuple[str, str], float] = defaultdict(float)
        self._counts: dict[tuple[str, str], int] = defaultdict(int)

    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        if not available_actions:
            return None

        if random.random() < self.epsilon:
            # Explore
            return random.choice(available_actions)
        else:
            # Exploit
            best_action = max(
                available_actions,
                key=lambda a: self._q_values[(state.state_id, a.action_id)],
            )
            return best_action

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        key = (state.state_id, action.action_id)
        self._counts[key] += 1

        # Incremental mean update
        n = self._counts[key]
        old_value = self._q_values[key]
        self._q_values[key] = old_value + (reward - old_value) / n

        # Decay epsilon
        self.epsilon *= self.decay

    def reset(self) -> None:
        """Reset the strategy."""
        self.epsilon = self.initial_epsilon
        self._q_values.clear()
        self._counts.clear()


class UCBStrategy(ExplorationStrategyBase):
    """Upper Confidence Bound (UCB) action selection."""

    strategy_type = ExplorationStrategy.UCB

    def __init__(self, c: float = 2.0):
        self.c = c
        self._values: dict[tuple[str, str], float] = defaultdict(float)
        self._counts: dict[tuple[str, str], int] = defaultdict(int)
        self._total_counts: dict[str, int] = defaultdict(int)

    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        if not available_actions:
            return None

        total = self._total_counts[state.state_id]
        if total == 0:
            return random.choice(available_actions)

        ucb_values = []
        for action in available_actions:
            key = (state.state_id, action.action_id)
            n = self._counts[key]

            if n == 0:
                ucb_values.append(float("inf"))
            else:
                exploitation = self._values[key]
                exploration = self.c * math.sqrt(math.log(total) / n)
                ucb_values.append(exploitation + exploration)

        best_idx = np.argmax(ucb_values)
        return available_actions[best_idx]

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        key = (state.state_id, action.action_id)
        self._counts[key] += 1
        self._total_counts[state.state_id] += 1

        n = self._counts[key]
        old_value = self._values[key]
        self._values[key] = old_value + (reward - old_value) / n


class ThompsonSamplingStrategy(ExplorationStrategyBase):
    """Thompson Sampling for action selection."""

    strategy_type = ExplorationStrategy.THOMPSON_SAMPLING

    def __init__(self):
        self._alpha: dict[tuple[str, str], float] = defaultdict(lambda: 1.0)
        self._beta: dict[tuple[str, str], float] = defaultdict(lambda: 1.0)

    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        if not available_actions:
            return None

        samples = []
        for action in available_actions:
            key = (state.state_id, action.action_id)
            sample = np.random.beta(self._alpha[key], self._beta[key])
            samples.append(sample)

        best_idx = np.argmax(samples)
        return available_actions[best_idx]

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        key = (state.state_id, action.action_id)

        # Normalize reward to 0-1 for beta distribution
        normalized_reward = max(0, min(1, (reward + 1) / 2))

        if random.random() < normalized_reward:
            self._alpha[key] += 1
        else:
            self._beta[key] += 1


class CuriosityDrivenStrategy(ExplorationStrategyBase):
    """Curiosity-driven exploration using novelty and prediction error."""

    strategy_type = ExplorationStrategy.CURIOSITY_DRIVEN

    def __init__(
        self,
        novelty_weight: float = 0.5,
        prediction_error_weight: float = 0.5,
    ):
        self.novelty_weight = novelty_weight
        self.prediction_error_weight = prediction_error_weight
        self._visit_counts: dict[str, int] = defaultdict(int)
        self._predictions: dict[tuple[str, str], str] = {}
        self._prediction_errors: dict[tuple[str, str], float] = defaultdict(float)

    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        if not available_actions:
            return None

        curiosity_scores = []
        for action in available_actions:
            # Novelty component
            key = (state.state_id, action.action_id)
            visit_count = self._visit_counts.get(key, 0)
            novelty = 1.0 / (1 + visit_count)

            # Prediction error component
            pred_error = self._prediction_errors.get(key, 1.0)

            # Combined curiosity
            curiosity = (
                self.novelty_weight * novelty +
                self.prediction_error_weight * pred_error
            )
            curiosity_scores.append(curiosity)

        # Softmax selection
        scores = np.array(curiosity_scores)
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / exp_scores.sum()

        chosen_idx = np.random.choice(len(available_actions), p=probs)
        return available_actions[chosen_idx]

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        key = (state.state_id, action.action_id)
        self._visit_counts[key] += 1

        # Update prediction error
        predicted = self._predictions.get(key)
        if predicted:
            if predicted != next_state.state_id:
                self._prediction_errors[key] = 1.0
            else:
                self._prediction_errors[key] *= 0.9

        # Update prediction
        self._predictions[key] = next_state.state_id


class GoalDirectedStrategy(ExplorationStrategyBase):
    """Goal-directed exploration using distance to goal."""

    strategy_type = ExplorationStrategy.GOAL_DIRECTED

    def __init__(self, goal_state_id: str | None = None):
        self.goal_state_id = goal_state_id
        self._distances: dict[str, float] = {}

    def set_goal(self, goal_state_id: str) -> None:
        """Set the goal state."""
        self.goal_state_id = goal_state_id
        self._distances.clear()

    def select_action(
        self,
        state: State,
        available_actions: list[Action],
        context: dict[str, Any] | None = None,
    ) -> Action | None:
        if not available_actions:
            return None

        if not self.goal_state_id:
            return random.choice(available_actions)

        # Estimate distance to goal for each action
        state_space = context.get("state_space") if context else None

        if state_space:
            scores = []
            for action in available_actions:
                # Get possible next states
                transitions = state_space.get_transitions(state.state_id)
                action_transitions = [t for t in transitions if t.action_id == action.action_id]

                if action_transitions:
                    # Use expected distance
                    avg_distance = sum(
                        self._estimate_distance(t.to_state_id, state_space)
                        for t in action_transitions
                    ) / len(action_transitions)
                    scores.append(-avg_distance)  # Negative for minimization
                else:
                    scores.append(0)

            best_idx = np.argmax(scores)
            return available_actions[best_idx]

        return random.choice(available_actions)

    def _estimate_distance(self, state_id: str, state_space: StateSpace) -> float:
        """Estimate distance from state to goal."""
        if state_id == self.goal_state_id:
            return 0

        if state_id in self._distances:
            return self._distances[state_id]

        # Simple heuristic: count of transitions needed
        # In practice, this could use A* or other pathfinding
        return 10.0  # Default estimate

    def update(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: State,
    ) -> None:
        # Update distance estimates
        if next_state.state_type == StateType.GOAL:
            self._distances[next_state.state_id] = 0
        elif state.state_id in self._distances:
            self._distances[next_state.state_id] = self._distances[state.state_id] + 1


# ============================================================
# Intrinsic Motivation
# ============================================================


class IntrinsicMotivation:
    """Calculates intrinsic motivation rewards."""

    def __init__(
        self,
        novelty_bonus: float = 0.1,
        learning_progress_bonus: float = 0.1,
    ):
        self.novelty_bonus = novelty_bonus
        self.learning_progress_bonus = learning_progress_bonus
        self._visit_counts: dict[str, int] = defaultdict(int)
        self._prediction_errors: list[float] = []

    def calculate(
        self,
        state: State,
        action: Action,
        next_state: State,
        extrinsic_reward: float,
    ) -> float:
        """Calculate total reward including intrinsic motivation."""
        # Novelty bonus
        visit_count = self._visit_counts[next_state.state_id]
        novelty_reward = self.novelty_bonus / (1 + visit_count)
        self._visit_counts[next_state.state_id] += 1

        # Learning progress bonus (based on prediction improvement)
        current_error = next_state.novelty_score
        self._prediction_errors.append(current_error)

        if len(self._prediction_errors) > 10:
            recent_errors = self._prediction_errors[-10:]
            old_errors = self._prediction_errors[-20:-10] if len(self._prediction_errors) > 20 else recent_errors
            progress = np.mean(old_errors) - np.mean(recent_errors)
            progress_reward = self.learning_progress_bonus * max(0, progress)
        else:
            progress_reward = 0

        total_reward = extrinsic_reward + novelty_reward + progress_reward
        return total_reward


# ============================================================
# Autonomous Explorer
# ============================================================


class AutonomousExplorer:
    """Main autonomous exploration agent."""

    def __init__(
        self,
        strategy: ExplorationStrategyBase | None = None,
        state_space: StateSpace | None = None,
    ):
        self.strategy = strategy or EpsilonGreedyStrategy()
        self.state_space = state_space or StateSpace()
        self.motivation = IntrinsicMotivation()

        self._current_state: State | None = None
        self._current_path: ExplorationPath | None = None
        self._paths: list[ExplorationPath] = []
        self._step_count = 0

    def set_strategy(self, strategy: ExplorationStrategyBase) -> None:
        """Set the exploration strategy."""
        self.strategy = strategy

    def set_initial_state(self, state: State) -> None:
        """Set the initial exploration state."""
        self._current_state = state
        self.state_space.add_state(state)

        # Start new path
        self._current_path = ExplorationPath(
            path_id=str(uuid4()),
            states=[state.state_id],
        )

    def add_action(self, action: Action) -> None:
        """Add an available action."""
        self.state_space.add_action(action)

    def explore_step(
        self,
        execute_action: Callable[[Action], tuple[State, float]],
    ) -> tuple[Action | None, State | None, float]:
        """Execute one exploration step."""
        if self._current_state is None:
            logger.warning("no_current_state")
            return None, None, 0.0

        # Get available actions
        available_actions = self.state_space.get_all_actions()
        if not available_actions:
            logger.warning("no_available_actions")
            return None, None, 0.0

        # Select action
        context = {"state_space": self.state_space}
        action = self.strategy.select_action(
            self._current_state,
            available_actions,
            context,
        )

        if action is None:
            return None, None, 0.0

        # Execute action
        next_state, extrinsic_reward = execute_action(action)

        # Add next state to space
        self.state_space.add_state(next_state)

        # Calculate intrinsic reward
        total_reward = self.motivation.calculate(
            self._current_state,
            action,
            next_state,
            extrinsic_reward,
        )

        # Record transition
        self.state_space.record_transition(
            self._current_state.state_id,
            action.action_id,
            next_state.state_id,
            total_reward,
        )

        # Update strategy
        self.strategy.update(
            self._current_state,
            action,
            total_reward,
            next_state,
        )

        # Update state
        self._current_state = next_state
        next_state.visit_count += 1
        next_state.total_reward += total_reward

        # Update path
        if self._current_path:
            self._current_path.states.append(next_state.state_id)
            self._current_path.actions.append(action.action_id)
            self._current_path.total_reward += total_reward
            self._current_path.length += 1

        self._step_count += 1

        logger.debug(
            "exploration_step",
            step=self._step_count,
            action=action.action_id,
            reward=total_reward,
        )

        return action, next_state, total_reward

    async def explore_async(
        self,
        execute_action: Callable[[Action], tuple[State, float]],
        max_steps: int = 100,
        stop_condition: Callable[[State], bool] | None = None,
    ) -> ExplorationPath:
        """Run exploration asynchronously."""
        for _ in range(max_steps):
            action, next_state, reward = self.explore_step(execute_action)

            if next_state is None:
                break

            if stop_condition and stop_condition(next_state):
                break

            await asyncio.sleep(0)  # Yield control

        # Finalize path
        if self._current_path:
            self._current_path.end_time = datetime.now()
            self._paths.append(self._current_path)
            result = self._current_path
            self._current_path = None
            return result

        return ExplorationPath(path_id=str(uuid4()))

    def explore_sync(
        self,
        execute_action: Callable[[Action], tuple[State, float]],
        max_steps: int = 100,
        stop_condition: Callable[[State], bool] | None = None,
    ) -> ExplorationPath:
        """Run exploration synchronously."""
        for _ in range(max_steps):
            action, next_state, reward = self.explore_step(execute_action)

            if next_state is None:
                break

            if stop_condition and stop_condition(next_state):
                break

        # Finalize path
        if self._current_path:
            self._current_path.end_time = datetime.now()
            self._paths.append(self._current_path)
            result = self._current_path
            self._current_path = None
            return result

        return ExplorationPath(path_id=str(uuid4()))

    def get_best_path(self) -> ExplorationPath | None:
        """Get the path with highest total reward."""
        if not self._paths:
            return None
        return max(self._paths, key=lambda p: p.total_reward)

    def get_most_visited_states(self, top_k: int = 10) -> list[tuple[State, int]]:
        """Get most frequently visited states."""
        states = self.state_space.get_all_states()
        sorted_states = sorted(states, key=lambda s: s.visit_count, reverse=True)
        return [(s, s.visit_count) for s in sorted_states[:top_k]]

    def get_exploration_stats(self) -> dict[str, Any]:
        """Get exploration statistics."""
        states = self.state_space.get_all_states()

        return {
            "total_steps": self._step_count,
            "total_states": len(states),
            "total_transitions": self.state_space.transition_count(),
            "total_paths": len(self._paths),
            "avg_path_length": np.mean([p.length for p in self._paths]) if self._paths else 0,
            "avg_path_reward": np.mean([p.total_reward for p in self._paths]) if self._paths else 0,
            "state_coverage": len([s for s in states if s.visit_count > 0]) / len(states) if states else 0,
        }

    def reset(self) -> None:
        """Reset exploration state."""
        self._current_state = None
        self._current_path = None
        self._step_count = 0


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_explorer: AutonomousExplorer | None = None


def get_autonomous_explorer() -> AutonomousExplorer:
    """Get the default autonomous explorer."""
    global _default_explorer
    if _default_explorer is None:
        _default_explorer = AutonomousExplorer()
    return _default_explorer


def create_explorer(
    strategy_type: ExplorationStrategy = ExplorationStrategy.EPSILON_GREEDY,
) -> AutonomousExplorer:
    """Create an explorer with specified strategy."""
    strategies: dict[ExplorationStrategy, type[ExplorationStrategyBase]] = {
        ExplorationStrategy.RANDOM: RandomStrategy,
        ExplorationStrategy.EPSILON_GREEDY: EpsilonGreedyStrategy,
        ExplorationStrategy.UCB: UCBStrategy,
        ExplorationStrategy.THOMPSON_SAMPLING: ThompsonSamplingStrategy,
        ExplorationStrategy.CURIOSITY_DRIVEN: CuriosityDrivenStrategy,
        ExplorationStrategy.GOAL_DIRECTED: GoalDirectedStrategy,
    }

    strategy_class = strategies.get(strategy_type, EpsilonGreedyStrategy)
    strategy = strategy_class()

    return AutonomousExplorer(strategy=strategy)
