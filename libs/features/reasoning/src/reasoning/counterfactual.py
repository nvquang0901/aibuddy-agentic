"""
Counterfactual Reasoning

"What-if" scenarios, alternative outcomes, and contrastive explanations.
"""

import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable

import structlog

from .models import (
    ContrastiveExplanation,
    Counterfactual,
    CounterfactualConfig,
    CounterfactualType,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
    WorldState,
)

logger = structlog.get_logger()


# =============================================================================
# World Model
# =============================================================================


class WorldModel:
    """Model of possible worlds for counterfactual reasoning."""

    def __init__(self):
        self._actual_world: WorldState | None = None
        self._possible_worlds: dict[str, WorldState] = {}
        self._transition_fn: Callable[[dict, dict], dict] | None = None

    def set_actual_world(self, variables: dict[str, Any]) -> WorldState:
        """Set the actual world state."""
        self._actual_world = WorldState(
            state_id=str(uuid.uuid4()),
            variables=variables,
            is_actual=True,
        )
        self._possible_worlds[self._actual_world.state_id] = self._actual_world
        return self._actual_world

    def get_actual_world(self) -> WorldState | None:
        return self._actual_world

    def set_transition_function(
        self,
        fn: Callable[[dict, dict], dict],
    ) -> None:
        """Set the world transition function."""
        self._transition_fn = fn

    def create_counterfactual_world(
        self,
        interventions: dict[str, Any],
        parent_state: WorldState | None = None,
    ) -> WorldState:
        """Create a counterfactual world with interventions."""
        parent = parent_state or self._actual_world

        if parent is None:
            raise ValueError("No actual world set")

        # Apply interventions
        new_variables = dict(parent.variables)
        new_variables.update(interventions)

        # Propagate effects if transition function defined
        if self._transition_fn:
            new_variables = self._transition_fn(parent.variables, interventions)

        cf_world = WorldState(
            state_id=str(uuid.uuid4()),
            variables=new_variables,
            is_actual=False,
            is_possible=True,
            parent_state_id=parent.state_id,
        )

        self._possible_worlds[cf_world.state_id] = cf_world
        return cf_world

    def get_world(self, state_id: str) -> WorldState | None:
        return self._possible_worlds.get(state_id)

    def compare_worlds(
        self,
        world1: WorldState,
        world2: WorldState,
    ) -> dict[str, tuple[Any, Any]]:
        """Compare two worlds and return differences."""
        differences = {}
        all_vars = set(world1.variables.keys()) | set(world2.variables.keys())

        for var in all_vars:
            val1 = world1.variables.get(var)
            val2 = world2.variables.get(var)
            if val1 != val2:
                differences[var] = (val1, val2)

        return differences

    def world_similarity(
        self,
        world1: WorldState,
        world2: WorldState,
    ) -> float:
        """Calculate similarity between worlds (0-1)."""
        differences = self.compare_worlds(world1, world2)
        all_vars = set(world1.variables.keys()) | set(world2.variables.keys())

        if not all_vars:
            return 1.0

        return 1.0 - len(differences) / len(all_vars)


# =============================================================================
# Counterfactual Generator
# =============================================================================


class CounterfactualGenerator(ABC):
    """Base class for counterfactual generators."""

    @abstractmethod
    def generate(
        self,
        actual_world: WorldState,
        target_variable: str,
        desired_outcome: Any,
    ) -> list[Counterfactual]:
        """Generate counterfactuals to achieve desired outcome."""
        pass


class MinimalInterventionGenerator(CounterfactualGenerator):
    """Generate counterfactuals with minimal interventions."""

    def __init__(
        self,
        world_model: WorldModel,
        max_interventions: int = 3,
    ):
        self.world_model = world_model
        self.max_interventions = max_interventions

    def generate(
        self,
        actual_world: WorldState,
        target_variable: str,
        desired_outcome: Any,
    ) -> list[Counterfactual]:
        counterfactuals = []

        # Try single interventions first
        for var, value in actual_world.variables.items():
            if var == target_variable:
                continue

            # Try flipping/changing the value
            for new_value in self._get_alternative_values(value):
                intervention = {var: new_value}
                cf_world = self.world_model.create_counterfactual_world(
                    intervention, actual_world
                )

                # Check if target achieved
                if cf_world.variables.get(target_variable) == desired_outcome:
                    cf = Counterfactual(
                        cf_id=str(uuid.uuid4()),
                        cf_type=CounterfactualType.WHAT_IF,
                        antecedent=f"If {var} had been {new_value}",
                        consequent=f"then {target_variable} would have been {desired_outcome}",
                        actual_world=actual_world,
                        counterfactual_world=cf_world,
                        probability=self.world_model.world_similarity(actual_world, cf_world),
                    )
                    counterfactuals.append(cf)

        # Sort by probability (similarity to actual world)
        counterfactuals.sort(key=lambda c: -c.probability)

        return counterfactuals

    def _get_alternative_values(self, value: Any) -> list[Any]:
        """Get alternative values for a variable."""
        if isinstance(value, bool):
            return [not value]
        elif isinstance(value, int):
            return [value + 1, value - 1, 0]
        elif isinstance(value, float):
            return [value * 1.1, value * 0.9, 0.0]
        elif isinstance(value, str):
            return []  # Can't generate string alternatives
        else:
            return []


class LLMCounterfactualGenerator(CounterfactualGenerator):
    """Generate counterfactuals using LLM."""

    def __init__(
        self,
        world_model: WorldModel,
        generate_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    ):
        self.world_model = world_model
        self._generate_fn = generate_fn

    def generate(
        self,
        actual_world: WorldState,
        target_variable: str,
        desired_outcome: Any,
    ) -> list[Counterfactual]:
        if not self._generate_fn:
            return []

        # Create prompt
        prompt = (
            f"Given the actual state: {actual_world.variables}\n"
            f"What minimal changes would cause {target_variable} to be {desired_outcome}?\n"
            f"Return as list of intervention dictionaries."
        )

        try:
            interventions_list = self._generate_fn(prompt)

            counterfactuals = []
            for interventions in interventions_list:
                cf_world = self.world_model.create_counterfactual_world(
                    interventions, actual_world
                )

                cf = Counterfactual(
                    cf_id=str(uuid.uuid4()),
                    cf_type=CounterfactualType.WHAT_IF,
                    antecedent=f"If {list(interventions.keys())} had been different",
                    consequent=f"then {target_variable} would have been {desired_outcome}",
                    actual_world=actual_world,
                    counterfactual_world=cf_world,
                    probability=self.world_model.world_similarity(actual_world, cf_world),
                )
                counterfactuals.append(cf)

            return counterfactuals

        except Exception as e:
            logger.warning("llm_counterfactual_failed", error=str(e))
            return []


# =============================================================================
# Contrastive Explainer
# =============================================================================


class ContrastiveExplainer:
    """Generate contrastive explanations (why X instead of Y)."""

    def __init__(self, world_model: WorldModel):
        self.world_model = world_model

    def explain(
        self,
        fact: str,
        foil: str,
        actual_world: WorldState,
    ) -> ContrastiveExplanation:
        """
        Generate explanation for why fact occurred instead of foil.

        Args:
            fact: What actually happened
            foil: What could have happened
            actual_world: The actual world state

        Returns:
            ContrastiveExplanation
        """
        # Parse fact and foil (simplified)
        fact_var, fact_val = self._parse_statement(fact)
        foil_var, foil_val = self._parse_statement(foil)

        # Find difference makers
        difference_makers = []

        # Try to create counterfactual world where foil is true
        if fact_var == foil_var:
            for var, value in actual_world.variables.items():
                if var == fact_var:
                    continue

                # Try intervention
                cf_world = self.world_model.create_counterfactual_world(
                    {var: self._flip_value(value)}, actual_world
                )

                if cf_world.variables.get(foil_var) == foil_val:
                    difference_makers.append(f"{var} = {value}")

        # Create counterfactual
        cf = None
        if difference_makers:
            cf_world = self.world_model.create_counterfactual_world(
                {fact_var: foil_val}, actual_world
            )
            cf = Counterfactual(
                cf_id=str(uuid.uuid4()),
                cf_type=CounterfactualType.IF_ONLY,
                antecedent=f"If only {difference_makers[0]} had been different",
                consequent=f"then {foil} would have occurred instead of {fact}",
                actual_world=actual_world,
                counterfactual_world=cf_world,
            )

        return ContrastiveExplanation(
            explanation_id=str(uuid.uuid4()),
            fact=fact,
            foil=foil,
            difference_makers=difference_makers,
            counterfactual=cf,
        )

    def _parse_statement(self, statement: str) -> tuple[str, Any]:
        """Parse a statement into variable and value."""
        # Simple parsing: "X = Y" format
        if " = " in statement:
            parts = statement.split(" = ")
            return parts[0].strip(), parts[1].strip()
        elif " is " in statement:
            parts = statement.split(" is ")
            return parts[0].strip(), parts[1].strip()
        else:
            return statement, True

    def _flip_value(self, value: Any) -> Any:
        """Get opposite/different value."""
        if isinstance(value, bool):
            return not value
        elif isinstance(value, int):
            return 1 - value
        elif isinstance(value, float):
            return -value if value != 0 else 1.0
        else:
            return value


# =============================================================================
# Counterfactual Reasoning Engine
# =============================================================================


class CounterfactualReasoning:
    """
    Counterfactual reasoning engine.

    Generates and evaluates "what-if" scenarios and
    provides contrastive explanations.
    """

    def __init__(
        self,
        config: CounterfactualConfig | None = None,
        world_model: WorldModel | None = None,
    ):
        self.config = config or CounterfactualConfig()
        self.world_model = world_model or WorldModel()
        self._generator = MinimalInterventionGenerator(
            self.world_model, self.config.max_interventions
        )
        self._explainer = ContrastiveExplainer(self.world_model)
        self._events: list[ReasoningEvent] = []

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.COUNTERFACTUAL,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    def set_actual_state(self, variables: dict[str, Any]) -> WorldState:
        """Set the actual world state."""
        return self.world_model.set_actual_world(variables)

    def set_transition_function(
        self,
        fn: Callable[[dict, dict], dict],
    ) -> None:
        """Set how interventions propagate to other variables."""
        self.world_model.set_transition_function(fn)

    def what_if(
        self,
        interventions: dict[str, Any],
    ) -> WorldState:
        """
        Ask "what if" with specific interventions.

        Args:
            interventions: Variables to change

        Returns:
            Resulting world state
        """
        return self.world_model.create_counterfactual_world(interventions)

    def how_to_achieve(
        self,
        target_variable: str,
        desired_outcome: Any,
    ) -> list[Counterfactual]:
        """
        Find ways to achieve a desired outcome.

        Args:
            target_variable: Variable to change
            desired_outcome: Desired value

        Returns:
            List of counterfactual scenarios
        """
        actual = self.world_model.get_actual_world()
        if actual is None:
            return []

        return self._generator.generate(actual, target_variable, desired_outcome)

    def why_not(
        self,
        fact: str,
        foil: str,
    ) -> ContrastiveExplanation:
        """
        Explain why fact occurred instead of foil.

        Args:
            fact: What actually happened
            foil: Alternative that didn't happen

        Returns:
            Contrastive explanation
        """
        actual = self.world_model.get_actual_world()
        if actual is None:
            return ContrastiveExplanation(
                explanation_id=str(uuid.uuid4()),
                fact=fact,
                foil=foil,
                difference_makers=[],
            )

        return self._explainer.explain(fact, foil, actual)

    def solve(
        self,
        query: str,
        state: dict[str, Any] | None = None,
    ) -> ReasoningResult:
        """
        Answer a counterfactual query.

        Args:
            query: Counterfactual question
            state: Optional state to set

        Returns:
            ReasoningResult with counterfactual answer
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"query": query[:100]})

        # Set state if provided
        if state:
            self.set_actual_state(state)

        actual = self.world_model.get_actual_world()
        if actual is None:
            end_time = datetime.now()
            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=query,
                solution=None,
                strategy_used=ReasoningStrategy.COUNTERFACTUAL,
                confidence=0.0,
                reasoning_trace=["No actual world state set"],
                events=self._events,
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        # Parse query (simplified)
        query_lower = query.lower()
        solution = None
        confidence = 0.0
        trace = []

        if "what if" in query_lower:
            # Extract intervention
            # Format: "What if X was Y?"
            trace.append("Analyzing 'what if' scenario")

            # Simple extraction
            parts = query_lower.replace("what if ", "").replace("?", "").split(" was ")
            if len(parts) == 2:
                var = parts[0].strip()
                val = parts[1].strip()

                # Try to find the variable
                for actual_var in actual.variables:
                    if actual_var.lower() == var:
                        cf_world = self.what_if({actual_var: val})
                        differences = self.world_model.compare_worlds(actual, cf_world)

                        solution = f"If {actual_var} was {val}, then: {cf_world.variables}"
                        confidence = 0.8
                        trace.append(f"Intervention: {actual_var} = {val}")
                        trace.append(f"Changes: {differences}")
                        break

        elif "how to" in query_lower or "how can" in query_lower:
            # Extract goal
            trace.append("Finding ways to achieve goal")

            parts = query_lower.replace("how to ", "").replace("how can i ", "").split(" be ")
            if len(parts) == 2:
                var = parts[0].strip()
                val = parts[1].strip().rstrip("?")

                for actual_var in actual.variables:
                    if actual_var.lower() == var:
                        counterfactuals = self.how_to_achieve(actual_var, val)

                        if counterfactuals:
                            best = counterfactuals[0]
                            solution = best.antecedent
                            confidence = best.probability
                            trace.append(f"Found {len(counterfactuals)} ways to achieve goal")
                            trace.append(f"Best option: {best.antecedent}")
                        break

        elif "why" in query_lower and "instead of" in query_lower:
            # Contrastive explanation
            trace.append("Generating contrastive explanation")

            parts = query_lower.replace("why ", "").split(" instead of ")
            if len(parts) == 2:
                fact = parts[0].strip()
                foil = parts[1].strip().rstrip("?")

                explanation = self.why_not(fact, foil)
                solution = f"Because: {', '.join(explanation.difference_makers) or 'No clear difference makers found'}"
                confidence = 0.7 if explanation.difference_makers else 0.3
                trace.append(f"Fact: {fact}")
                trace.append(f"Foil: {foil}")
                trace.append(f"Difference makers: {explanation.difference_makers}")

        if solution:
            self._emit_event(ReasoningEventType.SOLUTION_FOUND, {"solution": solution[:50]})
        else:
            self._emit_event(ReasoningEventType.FAILED, {"reason": "Could not parse query"})
            solution = "Could not understand the counterfactual query"

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=query,
            solution=solution,
            strategy_used=ReasoningStrategy.COUNTERFACTUAL,
            confidence=confidence,
            reasoning_trace=trace,
            events=self._events,
            metadata={
                "actual_state": actual.variables,
                "possible_worlds": len(self.world_model._possible_worlds),
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def get_actual_state(self) -> dict[str, Any] | None:
        """Get the current actual world state."""
        actual = self.world_model.get_actual_world()
        return actual.variables if actual else None


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: CounterfactualReasoning | None = None


def get_counterfactual_reasoning(
    config: CounterfactualConfig | None = None,
) -> CounterfactualReasoning:
    """Get or create CounterfactualReasoning instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = CounterfactualReasoning(config=config)

    return _default_engine


def what_if(
    actual_state: dict[str, Any],
    interventions: dict[str, Any],
    transition_fn: Callable[[dict, dict], dict] | None = None,
) -> dict[str, Any]:
    """
    Simple what-if analysis.

    Args:
        actual_state: Current state
        interventions: Changes to make
        transition_fn: How changes propagate

    Returns:
        Resulting state
    """
    engine = CounterfactualReasoning()
    engine.set_actual_state(actual_state)

    if transition_fn:
        engine.set_transition_function(transition_fn)

    cf_world = engine.what_if(interventions)
    return cf_world.variables


def explain_why_not(
    fact: str,
    foil: str,
    actual_state: dict[str, Any],
) -> list[str]:
    """
    Explain why fact occurred instead of foil.

    Args:
        fact: What happened
        foil: What didn't happen
        actual_state: Current state

    Returns:
        List of difference makers
    """
    engine = CounterfactualReasoning()
    engine.set_actual_state(actual_state)

    explanation = engine.why_not(fact, foil)
    return explanation.difference_makers
