"""
Causal Reasoning

Causal graphs (DAGs), intervention analysis (do-calculus),
causal effect estimation, and causal discovery.
"""

import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any

import structlog

from .models import (
    CausalConfig,
    CausalEdge,
    CausalEffect,
    CausalGraph,
    CausalNode,
    CausalRelationType,
    Intervention,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
)

logger = structlog.get_logger()


# =============================================================================
# Causal Graph Operations
# =============================================================================


class CausalDAG:
    """Directed Acyclic Graph for causal relationships."""

    def __init__(self, graph: CausalGraph | None = None):
        self._nodes: dict[str, CausalNode] = {}
        self._edges: dict[str, CausalEdge] = {}
        self._parents: dict[str, list[str]] = defaultdict(list)
        self._children: dict[str, list[str]] = defaultdict(list)
        self._graph_id = str(uuid.uuid4())

        if graph:
            for node in graph.nodes:
                self.add_node(node)
            for edge in graph.edges:
                self.add_edge(edge)
            self._graph_id = graph.graph_id

    def add_node(self, node: CausalNode) -> None:
        """Add a node to the graph."""
        self._nodes[node.node_id] = node

    def add_edge(self, edge: CausalEdge) -> None:
        """Add a directed edge (cause -> effect)."""
        if edge.source_id not in self._nodes or edge.target_id not in self._nodes:
            raise ValueError("Both nodes must exist in graph")

        # Check for cycles
        if self._would_create_cycle(edge.source_id, edge.target_id):
            raise ValueError("Adding this edge would create a cycle")

        self._edges[edge.edge_id] = edge
        self._parents[edge.target_id].append(edge.source_id)
        self._children[edge.source_id].append(edge.target_id)

    def _would_create_cycle(self, source: str, target: str) -> bool:
        """Check if adding edge would create a cycle."""
        # DFS from target to see if we can reach source
        visited = set()
        stack = [target]

        while stack:
            current = stack.pop()
            if current == source:
                return True
            if current in visited:
                continue
            visited.add(current)
            stack.extend(self._children.get(current, []))

        return False

    def get_node(self, node_id: str) -> CausalNode | None:
        return self._nodes.get(node_id)

    def get_parents(self, node_id: str) -> list[CausalNode]:
        """Get parent nodes (direct causes)."""
        return [self._nodes[pid] for pid in self._parents.get(node_id, [])]

    def get_children(self, node_id: str) -> list[CausalNode]:
        """Get child nodes (direct effects)."""
        return [self._nodes[cid] for cid in self._children.get(node_id, [])]

    def get_ancestors(self, node_id: str) -> set[str]:
        """Get all ancestor nodes (all causes)."""
        ancestors = set()
        stack = list(self._parents.get(node_id, []))

        while stack:
            current = stack.pop()
            if current not in ancestors:
                ancestors.add(current)
                stack.extend(self._parents.get(current, []))

        return ancestors

    def get_descendants(self, node_id: str) -> set[str]:
        """Get all descendant nodes (all effects)."""
        descendants = set()
        stack = list(self._children.get(node_id, []))

        while stack:
            current = stack.pop()
            if current not in descendants:
                descendants.add(current)
                stack.extend(self._children.get(current, []))

        return descendants

    def find_confounders(self, cause: str, effect: str) -> list[str]:
        """Find confounding variables between cause and effect."""
        cause_ancestors = self.get_ancestors(cause)
        effect_ancestors = self.get_ancestors(effect)

        # Confounders are common ancestors
        confounders = cause_ancestors & effect_ancestors

        return list(confounders)

    def find_mediators(self, cause: str, effect: str) -> list[str]:
        """Find mediating variables between cause and effect."""
        # Mediators are on paths from cause to effect
        cause_descendants = self.get_descendants(cause)
        effect_ancestors = self.get_ancestors(effect)

        mediators = cause_descendants & effect_ancestors

        return list(mediators)

    def is_d_separated(
        self,
        x: str,
        y: str,
        z: set[str],
    ) -> bool:
        """Check if X and Y are d-separated given Z."""
        # Simplified d-separation check
        # Full implementation would use Bayes-Ball algorithm

        # Check if there's an active path from X to Y given Z
        visited = set()

        def has_active_path(current: str, target: str, from_child: bool) -> bool:
            if current == target:
                return True

            if current in visited:
                return False
            visited.add(current)

            # Check parents (against arrow)
            if not from_child:
                for parent in self._parents.get(current, []):
                    if current not in z:  # Chain/fork not blocked
                        if has_active_path(parent, target, False):
                            return True

            # Check children (along arrow)
            for child in self._children.get(current, []):
                if current not in z:  # Chain not blocked
                    if has_active_path(child, target, True):
                        return True

            # Collider case
            if from_child:
                for parent in self._parents.get(current, []):
                    if current in z or any(d in z for d in self.get_descendants(current)):
                        if has_active_path(parent, target, False):
                            return True

            return False

        return not has_active_path(x, y, False)

    def to_graph(self) -> CausalGraph:
        """Convert to CausalGraph model."""
        return CausalGraph(
            graph_id=self._graph_id,
            nodes=list(self._nodes.values()),
            edges=list(self._edges.values()),
            confounders=[],
        )


# =============================================================================
# Interventions (Do-Calculus)
# =============================================================================


class InterventionEngine:
    """Handle interventions using do-calculus."""

    def __init__(self, dag: CausalDAG):
        self.dag = dag

    def do(self, intervention: Intervention) -> CausalDAG:
        """
        Apply intervention (do-operator).

        This creates a mutilated graph where incoming edges
        to the intervention target are removed.
        """
        # Create new graph
        new_graph = CausalGraph(
            graph_id=str(uuid.uuid4()),
            nodes=list(self.dag._nodes.values()),
            edges=[],
        )

        # Copy edges except those pointing to intervention target
        for edge in self.dag._edges.values():
            if edge.target_id != intervention.target_node:
                new_graph.edges.append(edge)

        # Mark intervention node
        target = self.dag.get_node(intervention.target_node)
        if target:
            target_copy = CausalNode(
                node_id=target.node_id,
                name=target.name,
                node_type=target.node_type,
                values=[intervention.set_value],
                is_observed=True,
                is_intervention=True,
                metadata=target.metadata,
            )
            new_graph.nodes = [
                n if n.node_id != target.node_id else target_copy
                for n in new_graph.nodes
            ]

        return CausalDAG(new_graph)

    def identify_effect(
        self,
        cause: str,
        effect: str,
    ) -> bool:
        """
        Check if causal effect is identifiable.

        Uses backdoor criterion.
        """
        confounders = self.dag.find_confounders(cause, effect)

        # Effect is identifiable if we can block all backdoor paths
        # by conditioning on observed variables
        for confounder in confounders:
            node = self.dag.get_node(confounder)
            if node and not node.is_observed:
                return False

        return True

    def get_adjustment_set(
        self,
        cause: str,
        effect: str,
    ) -> set[str]:
        """Get variables to adjust for (backdoor adjustment)."""
        # Find all confounders
        confounders = set(self.dag.find_confounders(cause, effect))

        # Don't include mediators or descendants of cause
        mediators = set(self.dag.find_mediators(cause, effect))
        cause_descendants = self.dag.get_descendants(cause)

        adjustment_set = confounders - mediators - cause_descendants

        return adjustment_set


# =============================================================================
# Causal Effect Estimation
# =============================================================================


class CausalEstimator(ABC):
    """Base class for causal effect estimators."""

    @abstractmethod
    def estimate(
        self,
        data: list[dict[str, Any]],
        cause: str,
        effect: str,
        adjustment_set: set[str],
    ) -> CausalEffect:
        """Estimate causal effect."""
        pass


class DifferenceInMeansEstimator(CausalEstimator):
    """Simple difference in means estimator."""

    def estimate(
        self,
        data: list[dict[str, Any]],
        cause: str,
        effect: str,
        adjustment_set: set[str],
    ) -> CausalEffect:
        if not data:
            return CausalEffect(
                effect_id=str(uuid.uuid4()),
                cause=cause,
                effect=effect,
                ate=0.0,
                is_identifiable=False,
            )

        # Split by treatment
        treated = [d for d in data if d.get(cause) == 1]
        control = [d for d in data if d.get(cause) == 0]

        if not treated or not control:
            return CausalEffect(
                effect_id=str(uuid.uuid4()),
                cause=cause,
                effect=effect,
                ate=0.0,
                is_identifiable=True,
            )

        # Calculate means
        treated_mean = sum(d.get(effect, 0) for d in treated) / len(treated)
        control_mean = sum(d.get(effect, 0) for d in control) / len(control)

        ate = treated_mean - control_mean

        # Simple confidence interval (assuming normal)
        n_treated = len(treated)
        n_control = len(control)
        se = ((1 / n_treated) + (1 / n_control)) ** 0.5

        return CausalEffect(
            effect_id=str(uuid.uuid4()),
            cause=cause,
            effect=effect,
            ate=ate,
            confidence_interval=(ate - 1.96 * se, ate + 1.96 * se),
            p_value=0.05,  # Placeholder
            is_identifiable=True,
        )


class StratifiedEstimator(CausalEstimator):
    """Stratified estimator for adjustment."""

    def estimate(
        self,
        data: list[dict[str, Any]],
        cause: str,
        effect: str,
        adjustment_set: set[str],
    ) -> CausalEffect:
        if not data or not adjustment_set:
            return DifferenceInMeansEstimator().estimate(data, cause, effect, adjustment_set)

        # Create strata
        strata: dict[tuple, list[dict]] = defaultdict(list)
        for d in data:
            key = tuple(d.get(adj) for adj in sorted(adjustment_set))
            strata[key].append(d)

        # Estimate within each stratum
        weighted_effects = []
        total_weight = 0

        for key, stratum_data in strata.items():
            if len(stratum_data) < 2:
                continue

            treated = [d for d in stratum_data if d.get(cause) == 1]
            control = [d for d in stratum_data if d.get(cause) == 0]

            if treated and control:
                treated_mean = sum(d.get(effect, 0) for d in treated) / len(treated)
                control_mean = sum(d.get(effect, 0) for d in control) / len(control)
                stratum_effect = treated_mean - control_mean
                weight = len(stratum_data)
                weighted_effects.append(stratum_effect * weight)
                total_weight += weight

        if total_weight == 0:
            return CausalEffect(
                effect_id=str(uuid.uuid4()),
                cause=cause,
                effect=effect,
                ate=0.0,
                is_identifiable=True,
            )

        ate = sum(weighted_effects) / total_weight

        return CausalEffect(
            effect_id=str(uuid.uuid4()),
            cause=cause,
            effect=effect,
            ate=ate,
            confidence_interval=(ate - 0.5, ate + 0.5),  # Placeholder
            is_identifiable=True,
        )


# =============================================================================
# Causal Discovery
# =============================================================================


class CausalDiscovery:
    """Discover causal structure from data."""

    def __init__(self, config: CausalConfig | None = None):
        self.config = config or CausalConfig()

    def discover(
        self,
        data: list[dict[str, Any]],
        variables: list[str] | None = None,
    ) -> CausalDAG:
        """
        Discover causal structure from data.

        Uses a simplified PC algorithm approach.
        """
        if not data:
            return CausalDAG()

        # Get variables
        if variables is None:
            variables = list(data[0].keys())

        # Create nodes
        dag = CausalDAG()
        for var in variables:
            node = CausalNode(
                node_id=var,
                name=var,
            )
            dag.add_node(node)

        # Compute correlations and infer edges
        correlations = self._compute_correlations(data, variables)

        # Add edges based on correlation strength
        for (v1, v2), corr in correlations.items():
            if abs(corr) > 0.3:  # Threshold
                # Simple heuristic: earlier variable causes later
                if variables.index(v1) < variables.index(v2):
                    edge = CausalEdge(
                        edge_id=str(uuid.uuid4()),
                        source_id=v1,
                        target_id=v2,
                        strength=abs(corr),
                        confidence=abs(corr),
                    )
                    try:
                        dag.add_edge(edge)
                    except ValueError:
                        pass  # Skip if would create cycle

        return dag

    def _compute_correlations(
        self,
        data: list[dict[str, Any]],
        variables: list[str],
    ) -> dict[tuple[str, str], float]:
        """Compute pairwise correlations."""
        correlations = {}
        n = len(data)

        for i, v1 in enumerate(variables):
            for v2 in variables[i + 1:]:
                # Get values
                x = [d.get(v1, 0) for d in data]
                y = [d.get(v2, 0) for d in data]

                # Compute correlation
                mean_x = sum(x) / n
                mean_y = sum(y) / n

                cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
                std_x = (sum((xi - mean_x) ** 2 for xi in x) / n) ** 0.5
                std_y = (sum((yi - mean_y) ** 2 for yi in y) / n) ** 0.5

                if std_x > 0 and std_y > 0:
                    corr = cov / (std_x * std_y)
                else:
                    corr = 0.0

                correlations[(v1, v2)] = corr

        return correlations


# =============================================================================
# Causal Reasoning Engine
# =============================================================================


class CausalReasoning:
    """
    Causal reasoning engine.

    Provides causal graph construction, intervention analysis,
    and causal effect estimation.
    """

    def __init__(
        self,
        config: CausalConfig | None = None,
        dag: CausalDAG | None = None,
    ):
        self.config = config or CausalConfig()
        self.dag = dag or CausalDAG()
        self._intervention_engine = InterventionEngine(self.dag)
        self._estimator = StratifiedEstimator()
        self._discovery = CausalDiscovery(self.config)
        self._events: list[ReasoningEvent] = []

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.CAUSAL,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    def add_variable(
        self,
        name: str,
        values: list[Any] | None = None,
        is_observed: bool = True,
    ) -> CausalNode:
        """Add a variable to the causal graph."""
        node = CausalNode(
            node_id=name,
            name=name,
            values=values or [],
            is_observed=is_observed,
        )
        self.dag.add_node(node)
        return node

    def add_cause(
        self,
        cause: str,
        effect: str,
        strength: float = 1.0,
        relation_type: CausalRelationType = CausalRelationType.DIRECT,
    ) -> CausalEdge:
        """Add a causal relationship."""
        edge = CausalEdge(
            edge_id=str(uuid.uuid4()),
            source_id=cause,
            target_id=effect,
            strength=strength,
            relation_type=relation_type,
        )
        self.dag.add_edge(edge)
        return edge

    def intervene(
        self,
        variable: str,
        value: Any,
    ) -> CausalDAG:
        """
        Apply an intervention (do-operator).

        Args:
            variable: Variable to intervene on
            value: Value to set

        Returns:
            Mutilated graph with intervention applied
        """
        intervention = Intervention(
            intervention_id=str(uuid.uuid4()),
            target_node=variable,
            set_value=value,
        )
        return self._intervention_engine.do(intervention)

    def estimate_effect(
        self,
        cause: str,
        effect: str,
        data: list[dict[str, Any]],
    ) -> CausalEffect:
        """
        Estimate causal effect of cause on effect.

        Args:
            cause: Cause variable
            effect: Effect variable
            data: Observational data

        Returns:
            CausalEffect with ATE estimate
        """
        # Check identifiability
        if not self._intervention_engine.identify_effect(cause, effect):
            return CausalEffect(
                effect_id=str(uuid.uuid4()),
                cause=cause,
                effect=effect,
                ate=0.0,
                is_identifiable=False,
            )

        # Get adjustment set
        adjustment_set = self._intervention_engine.get_adjustment_set(cause, effect)

        # Estimate
        return self._estimator.estimate(data, cause, effect, adjustment_set)

    def discover_structure(
        self,
        data: list[dict[str, Any]],
        variables: list[str] | None = None,
    ) -> CausalDAG:
        """
        Discover causal structure from data.

        Args:
            data: Observational data
            variables: Variables to include

        Returns:
            Discovered causal DAG
        """
        discovered = self._discovery.discover(data, variables)
        self.dag = discovered
        self._intervention_engine = InterventionEngine(self.dag)
        return discovered

    def solve(
        self,
        query: str,
        data: list[dict[str, Any]] | None = None,
    ) -> ReasoningResult:
        """
        Answer a causal query.

        Args:
            query: Causal query (e.g., "What is the effect of X on Y?")
            data: Optional observational data

        Returns:
            ReasoningResult with causal answer
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"query": query[:100]})

        # Parse query (simplified)
        cause = None
        effect = None

        if "effect of" in query.lower():
            parts = query.lower().split("effect of")
            if len(parts) > 1:
                rest = parts[1]
                if " on " in rest:
                    cause_effect = rest.split(" on ")
                    cause = cause_effect[0].strip()
                    effect = cause_effect[1].strip().rstrip("?")

        if not cause or not effect:
            end_time = datetime.now()
            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=query,
                solution=None,
                strategy_used=ReasoningStrategy.CAUSAL,
                confidence=0.0,
                reasoning_trace=["Could not parse causal query"],
                events=self._events,
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        # Estimate effect if data provided
        if data:
            effect_estimate = self.estimate_effect(cause, effect, data)
            self._emit_event(
                ReasoningEventType.SOLUTION_FOUND,
                {"cause": cause, "effect": effect, "ate": effect_estimate.ate}
            )

            solution = f"The causal effect of {cause} on {effect} is {effect_estimate.ate:.3f}"
            confidence = 0.9 if effect_estimate.is_identifiable else 0.5

            trace = [
                f"Identified cause: {cause}",
                f"Identified effect: {effect}",
                f"Confounders: {self.dag.find_confounders(cause, effect)}",
                f"Adjustment set: {self._intervention_engine.get_adjustment_set(cause, effect)}",
                f"ATE estimate: {effect_estimate.ate:.3f}",
                f"95% CI: {effect_estimate.confidence_interval}",
            ]
        else:
            # Qualitative analysis only
            confounders = self.dag.find_confounders(cause, effect)
            mediators = self.dag.find_mediators(cause, effect)

            solution = f"To estimate effect of {cause} on {effect}, control for: {confounders}"
            confidence = 0.7

            trace = [
                f"Identified cause: {cause}",
                f"Identified effect: {effect}",
                f"Confounders to control: {confounders}",
                f"Mediators: {mediators}",
            ]

            self._emit_event(
                ReasoningEventType.SOLUTION_FOUND,
                {"cause": cause, "effect": effect, "confounders": confounders}
            )

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=query,
            solution=solution,
            strategy_used=ReasoningStrategy.CAUSAL,
            confidence=confidence,
            reasoning_trace=trace,
            events=self._events,
            metadata={
                "cause": cause,
                "effect": effect,
                "graph_nodes": len(self.dag._nodes),
                "graph_edges": len(self.dag._edges),
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def get_graph(self) -> CausalGraph:
        """Get the current causal graph."""
        return self.dag.to_graph()


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: CausalReasoning | None = None


def get_causal_reasoning(
    config: CausalConfig | None = None,
    dag: CausalDAG | None = None,
) -> CausalReasoning:
    """Get or create CausalReasoning instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = CausalReasoning(config=config, dag=dag)

    return _default_engine


def estimate_causal_effect(
    cause: str,
    effect: str,
    data: list[dict[str, Any]],
    confounders: list[str] | None = None,
) -> CausalEffect:
    """
    Estimate causal effect with adjustment.

    Args:
        cause: Cause variable
        effect: Effect variable
        data: Observational data
        confounders: Variables to adjust for
    """
    engine = CausalReasoning()

    # Add nodes
    engine.add_variable(cause)
    engine.add_variable(effect)

    for conf in confounders or []:
        engine.add_variable(conf)
        engine.add_cause(conf, cause)
        engine.add_cause(conf, effect)

    engine.add_cause(cause, effect)

    return engine.estimate_effect(cause, effect, data)


def discover_causes(
    data: list[dict[str, Any]],
    target: str,
) -> list[str]:
    """
    Discover potential causes of a target variable.

    Args:
        data: Observational data
        target: Target variable

    Returns:
        List of potential cause variables
    """
    engine = CausalReasoning()
    dag = engine.discover_structure(data)

    return [n.name for n in dag.get_parents(target)]
