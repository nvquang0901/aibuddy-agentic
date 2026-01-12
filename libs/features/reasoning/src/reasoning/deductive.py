"""
Deductive Reasoning

Formal logic rules, syllogism, forward and backward chaining,
modus ponens, and modus tollens inference.
"""

import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any

import structlog

from .models import (
    DeductiveConfig,
    LogicalOperator,
    Proposition,
    PropositionType,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
    Rule,
    Syllogism,
)

logger = structlog.get_logger()


# =============================================================================
# Knowledge Base
# =============================================================================


class KnowledgeBase:
    """Store facts and rules for deductive reasoning."""

    def __init__(self):
        self._facts: dict[str, Proposition] = {}
        self._rules: dict[str, Rule] = {}
        self._fact_index: dict[str, list[str]] = defaultdict(list)  # content -> fact_ids

    def add_fact(self, proposition: Proposition) -> None:
        """Add a fact to the knowledge base."""
        self._facts[proposition.prop_id] = proposition
        content_key = proposition.content.lower().strip()
        self._fact_index[content_key].append(proposition.prop_id)
        logger.debug("fact_added", prop_id=proposition.prop_id, content=proposition.content[:50])

    def add_rule(self, rule: Rule) -> None:
        """Add a rule to the knowledge base."""
        self._rules[rule.rule_id] = rule
        logger.debug("rule_added", rule_id=rule.rule_id, name=rule.name)

    def get_fact(self, prop_id: str) -> Proposition | None:
        """Get a fact by ID."""
        return self._facts.get(prop_id)

    def get_rule(self, rule_id: str) -> Rule | None:
        """Get a rule by ID."""
        return self._rules.get(rule_id)

    def find_fact(self, content: str) -> Proposition | None:
        """Find a fact by content."""
        content_key = content.lower().strip()
        fact_ids = self._fact_index.get(content_key, [])
        if fact_ids:
            return self._facts.get(fact_ids[0])
        return None

    def is_known(self, content: str) -> bool:
        """Check if a fact is known."""
        return self.find_fact(content) is not None

    def get_truth_value(self, content: str) -> bool | None:
        """Get truth value of a proposition."""
        fact = self.find_fact(content)
        return fact.truth_value if fact else None

    def all_facts(self) -> list[Proposition]:
        """Get all facts."""
        return list(self._facts.values())

    def all_rules(self) -> list[Rule]:
        """Get all rules."""
        return list(self._rules.values())

    def clear(self) -> None:
        """Clear all facts and rules."""
        self._facts.clear()
        self._rules.clear()
        self._fact_index.clear()


# =============================================================================
# Inference Engines
# =============================================================================


class InferenceEngine(ABC):
    """Base class for inference engines."""

    @abstractmethod
    def infer(
        self,
        kb: KnowledgeBase,
        goal: Proposition | None = None,
        max_steps: int = 100,
    ) -> list[Proposition]:
        """Perform inference and return derived facts."""
        pass


class ForwardChaining(InferenceEngine):
    """Forward chaining inference (data-driven)."""

    def infer(
        self,
        kb: KnowledgeBase,
        goal: Proposition | None = None,
        max_steps: int = 100,
    ) -> list[Proposition]:
        derived: list[Proposition] = []
        known_contents = {f.content.lower() for f in kb.all_facts()}
        steps = 0

        while steps < max_steps:
            new_facts_added = False

            for rule in kb.all_rules():
                # Check if all premises are satisfied
                all_premises_true = True
                for premise in rule.premises:
                    premise_content = premise.content.lower()
                    if premise_content not in known_contents:
                        all_premises_true = False
                        break
                    # Check truth value if known
                    fact = kb.find_fact(premise.content)
                    if fact and fact.truth_value is False:
                        all_premises_true = False
                        break

                if all_premises_true:
                    conclusion_content = rule.conclusion.content.lower()
                    if conclusion_content not in known_contents:
                        # Derive new fact
                        new_fact = Proposition(
                            prop_id=str(uuid.uuid4()),
                            content=rule.conclusion.content,
                            prop_type=rule.conclusion.prop_type,
                            truth_value=True,
                            metadata={"derived_from_rule": rule.rule_id},
                        )
                        kb.add_fact(new_fact)
                        derived.append(new_fact)
                        known_contents.add(conclusion_content)
                        new_facts_added = True

                        logger.debug(
                            "derived_fact",
                            rule=rule.name,
                            conclusion=new_fact.content[:50],
                        )

                        # Check if goal reached
                        if goal and conclusion_content == goal.content.lower():
                            return derived

            if not new_facts_added:
                break

            steps += 1

        return derived


class BackwardChaining(InferenceEngine):
    """Backward chaining inference (goal-driven)."""

    def __init__(self):
        self._visited: set[str] = set()

    def infer(
        self,
        kb: KnowledgeBase,
        goal: Proposition | None = None,
        max_steps: int = 100,
    ) -> list[Proposition]:
        if goal is None:
            return []

        self._visited = set()
        derived: list[Proposition] = []

        if self._prove(kb, goal, derived, 0, max_steps):
            return derived

        return []

    def _prove(
        self,
        kb: KnowledgeBase,
        goal: Proposition,
        derived: list[Proposition],
        depth: int,
        max_depth: int,
    ) -> bool:
        """Try to prove a goal."""
        if depth > max_depth:
            return False

        goal_content = goal.content.lower()

        # Check if already visited (avoid cycles)
        if goal_content in self._visited:
            return False
        self._visited.add(goal_content)

        # Check if goal is already known
        fact = kb.find_fact(goal.content)
        if fact and fact.truth_value is True:
            return True

        # Try to prove using rules
        for rule in kb.all_rules():
            if rule.conclusion.content.lower() == goal_content:
                # Try to prove all premises
                all_proven = True
                for premise in rule.premises:
                    if not self._prove(kb, premise, derived, depth + 1, max_depth):
                        all_proven = False
                        break

                if all_proven:
                    # Derive the goal
                    new_fact = Proposition(
                        prop_id=str(uuid.uuid4()),
                        content=goal.content,
                        prop_type=goal.prop_type,
                        truth_value=True,
                        metadata={"derived_from_rule": rule.rule_id},
                    )
                    kb.add_fact(new_fact)
                    derived.append(new_fact)
                    return True

        return False


# =============================================================================
# Inference Rules
# =============================================================================


class ModusPonens:
    """Modus Ponens: If P then Q; P; therefore Q."""

    def apply(
        self,
        kb: KnowledgeBase,
        implication: Rule,
    ) -> Proposition | None:
        """Apply modus ponens if applicable."""
        # Check if all premises are true
        for premise in implication.premises:
            fact = kb.find_fact(premise.content)
            if not fact or fact.truth_value is not True:
                return None

        # Derive conclusion
        return Proposition(
            prop_id=str(uuid.uuid4()),
            content=implication.conclusion.content,
            prop_type=implication.conclusion.prop_type,
            truth_value=True,
            metadata={"inference": "modus_ponens", "rule": implication.rule_id},
        )


class ModusTollens:
    """Modus Tollens: If P then Q; not Q; therefore not P."""

    def apply(
        self,
        kb: KnowledgeBase,
        implication: Rule,
    ) -> list[Proposition]:
        """Apply modus tollens if applicable."""
        # Check if conclusion is false
        conclusion_fact = kb.find_fact(implication.conclusion.content)
        if not conclusion_fact or conclusion_fact.truth_value is not False:
            return []

        # Derive negation of premises
        derived = []
        for premise in implication.premises:
            negated = Proposition(
                prop_id=str(uuid.uuid4()),
                content=f"not({premise.content})",
                prop_type=PropositionType.COMPOUND,
                truth_value=True,
                metadata={"inference": "modus_tollens", "rule": implication.rule_id},
            )
            derived.append(negated)

        return derived


class HypotheticalSyllogism:
    """Hypothetical Syllogism: If P then Q; If Q then R; therefore If P then R."""

    def apply(
        self,
        rule1: Rule,
        rule2: Rule,
    ) -> Rule | None:
        """Apply hypothetical syllogism if applicable."""
        # Check if conclusion of rule1 matches premise of rule2
        if len(rule2.premises) != 1:
            return None

        if rule1.conclusion.content.lower() != rule2.premises[0].content.lower():
            return None

        # Create chained rule
        return Rule(
            rule_id=str(uuid.uuid4()),
            name=f"chain({rule1.name}, {rule2.name})",
            premises=rule1.premises,
            conclusion=rule2.conclusion,
            metadata={"inference": "hypothetical_syllogism"},
        )


class DisjunctiveSyllogism:
    """Disjunctive Syllogism: P or Q; not P; therefore Q."""

    def apply(
        self,
        kb: KnowledgeBase,
        disjunction: Proposition,  # P or Q
        negated: Proposition,  # not P
    ) -> Proposition | None:
        """Apply disjunctive syllogism."""
        # Parse disjunction (simplified)
        if " or " not in disjunction.content.lower():
            return None

        parts = disjunction.content.lower().split(" or ")
        if len(parts) != 2:
            return None

        p, q = parts[0].strip(), parts[1].strip()

        # Check which one is negated
        negated_content = negated.content.lower()
        if negated_content == f"not({p})" or negated_content == f"not {p}":
            return Proposition(
                prop_id=str(uuid.uuid4()),
                content=q,
                truth_value=True,
                metadata={"inference": "disjunctive_syllogism"},
            )
        elif negated_content == f"not({q})" or negated_content == f"not {q}":
            return Proposition(
                prop_id=str(uuid.uuid4()),
                content=p,
                truth_value=True,
                metadata={"inference": "disjunctive_syllogism"},
            )

        return None


# =============================================================================
# Syllogism Analyzer
# =============================================================================


class SyllogismAnalyzer:
    """Analyze and validate syllogistic arguments."""

    # Valid syllogistic forms
    VALID_FORMS = {
        "AAA-1": True,  # Barbara
        "EAE-1": True,  # Celarent
        "AII-1": True,  # Darii
        "EIO-1": True,  # Ferio
        "AEE-2": True,  # Camestres
        "EAE-2": True,  # Cesare
        "EIO-2": True,  # Festino
        "AOO-2": True,  # Baroco
        "AII-3": True,  # Datisi
        "IAI-3": True,  # Disamis
        "EIO-3": True,  # Ferison
        "OAO-3": True,  # Bocardo
        "AEE-4": True,  # Camenes
        "IAI-4": True,  # Dimaris
        "EIO-4": True,  # Fresison
    }

    def analyze(self, syllogism: Syllogism) -> Syllogism:
        """Analyze a syllogism and determine validity."""
        form = self._identify_form(syllogism)
        syllogism.form = form
        syllogism.is_valid = form in self.VALID_FORMS

        return syllogism

    def _identify_form(self, syllogism: Syllogism) -> str:
        """Identify the form of a syllogism."""
        major_type = self._get_proposition_form(syllogism.major_premise)
        minor_type = self._get_proposition_form(syllogism.minor_premise)
        conclusion_type = self._get_proposition_form(syllogism.conclusion)
        figure = self._identify_figure(syllogism)

        return f"{major_type}{minor_type}{conclusion_type}-{figure}"

    def _get_proposition_form(self, prop: Proposition) -> str:
        """Get A, E, I, or O form of proposition."""
        content = prop.content.lower()

        if "all" in content and "not" not in content:
            return "A"  # Universal affirmative
        elif "no" in content or ("all" in content and "not" in content):
            return "E"  # Universal negative
        elif "some" in content and "not" not in content:
            return "I"  # Particular affirmative
        else:
            return "O"  # Particular negative

    def _identify_figure(self, syllogism: Syllogism) -> int:
        """Identify the figure (1-4) of syllogism."""
        # Simplified - return 1 as default
        # In full implementation, would analyze term positions
        return 1

    def create_syllogism(
        self,
        major_premise: str,
        minor_premise: str,
        conclusion: str,
    ) -> Syllogism:
        """Create a syllogism from strings."""
        syllogism = Syllogism(
            syllogism_id=str(uuid.uuid4()),
            major_premise=Proposition(
                prop_id=str(uuid.uuid4()),
                content=major_premise,
                prop_type=PropositionType.UNIVERSAL,
            ),
            minor_premise=Proposition(
                prop_id=str(uuid.uuid4()),
                content=minor_premise,
                prop_type=PropositionType.UNIVERSAL,
            ),
            conclusion=Proposition(
                prop_id=str(uuid.uuid4()),
                content=conclusion,
            ),
        )

        return self.analyze(syllogism)


# =============================================================================
# Deductive Reasoning Engine
# =============================================================================


class DeductiveReasoning:
    """
    Deductive reasoning engine.

    Implements formal logic with forward/backward chaining,
    inference rules, and syllogistic reasoning.
    """

    def __init__(
        self,
        config: DeductiveConfig | None = None,
        kb: KnowledgeBase | None = None,
    ):
        self.config = config or DeductiveConfig()
        self.kb = kb or KnowledgeBase()
        self._forward = ForwardChaining()
        self._backward = BackwardChaining()
        self._modus_ponens = ModusPonens()
        self._modus_tollens = ModusTollens()
        self._syllogism_analyzer = SyllogismAnalyzer()
        self._events: list[ReasoningEvent] = []

    def _emit_event(self, event_type: ReasoningEventType, details: dict[str, Any] = None) -> None:
        """Emit a reasoning event."""
        event = ReasoningEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            strategy=ReasoningStrategy.DEDUCTIVE,
            details=details or {},
        )
        self._events.append(event)
        logger.debug("reasoning_event", event_type=event_type.value, **event.details)

    def add_fact(self, content: str, truth_value: bool = True) -> Proposition:
        """Add a fact to the knowledge base."""
        prop = Proposition(
            prop_id=str(uuid.uuid4()),
            content=content,
            truth_value=truth_value,
        )
        self.kb.add_fact(prop)
        return prop

    def add_rule(
        self,
        name: str,
        premises: list[str],
        conclusion: str,
        confidence: float = 1.0,
    ) -> Rule:
        """Add a rule to the knowledge base."""
        premise_props = [
            Proposition(prop_id=str(uuid.uuid4()), content=p)
            for p in premises
        ]
        conclusion_prop = Proposition(
            prop_id=str(uuid.uuid4()),
            content=conclusion,
        )

        rule = Rule(
            rule_id=str(uuid.uuid4()),
            name=name,
            premises=premise_props,
            conclusion=conclusion_prop,
            confidence=confidence,
        )
        self.kb.add_rule(rule)
        return rule

    def prove(
        self,
        goal: str,
        method: str = "auto",
    ) -> ReasoningResult:
        """
        Prove a goal using deductive reasoning.

        Args:
            goal: The proposition to prove
            method: "forward", "backward", or "auto"

        Returns:
            ReasoningResult with proof or failure
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"goal": goal[:100]})

        goal_prop = Proposition(
            prop_id=str(uuid.uuid4()),
            content=goal,
        )

        derived: list[Proposition] = []

        if method == "forward" or (method == "auto" and self.config.enable_forward_chaining):
            derived = self._forward.infer(
                self.kb,
                goal_prop,
                self.config.max_inference_depth,
            )
            self._emit_event(
                ReasoningEventType.STEP_COMPLETED,
                {"method": "forward_chaining", "derived": len(derived)}
            )

        if not derived and (method == "backward" or method == "auto"):
            if self.config.enable_backward_chaining:
                derived = self._backward.infer(
                    self.kb,
                    goal_prop,
                    self.config.max_inference_depth,
                )
                self._emit_event(
                    ReasoningEventType.STEP_COMPLETED,
                    {"method": "backward_chaining", "derived": len(derived)}
                )

        # Check if goal was proven
        proven = self.kb.find_fact(goal) is not None

        if proven:
            self._emit_event(ReasoningEventType.SOLUTION_FOUND, {"goal": goal[:50]})
        else:
            self._emit_event(ReasoningEventType.FAILED, {"reason": "Could not prove goal"})

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {"proven": proven})

        # Build reasoning trace
        trace = []
        for prop in derived:
            rule_id = prop.metadata.get("derived_from_rule", "unknown")
            trace.append(f"Derived '{prop.content}' using rule {rule_id}")

        if proven:
            trace.append(f"Therefore: {goal}")

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=f"Prove: {goal}",
            solution=goal if proven else None,
            strategy_used=ReasoningStrategy.DEDUCTIVE,
            confidence=1.0 if proven else 0.0,
            reasoning_trace=trace,
            events=self._events,
            metadata={
                "method": method,
                "derived_facts": len(derived),
                "proven": proven,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def apply_modus_ponens(self) -> list[Proposition]:
        """Apply modus ponens to all applicable rules."""
        derived = []

        for rule in self.kb.all_rules():
            if self.config.use_modus_ponens:
                result = self._modus_ponens.apply(self.kb, rule)
                if result and not self.kb.is_known(result.content):
                    self.kb.add_fact(result)
                    derived.append(result)

        return derived

    def apply_modus_tollens(self) -> list[Proposition]:
        """Apply modus tollens to all applicable rules."""
        derived = []

        for rule in self.kb.all_rules():
            if self.config.use_modus_tollens:
                results = self._modus_tollens.apply(self.kb, rule)
                for result in results:
                    if not self.kb.is_known(result.content):
                        self.kb.add_fact(result)
                        derived.append(result)

        return derived

    def validate_syllogism(
        self,
        major_premise: str,
        minor_premise: str,
        conclusion: str,
    ) -> Syllogism:
        """Validate a syllogistic argument."""
        return self._syllogism_analyzer.create_syllogism(
            major_premise,
            minor_premise,
            conclusion,
        )

    def solve(
        self,
        query: str,
        facts: list[str] | None = None,
        rules: list[tuple[str, list[str], str]] | None = None,
    ) -> ReasoningResult:
        """
        Solve a deductive reasoning problem.

        Args:
            query: The question or goal to prove
            facts: List of known facts
            rules: List of (name, premises, conclusion) tuples

        Returns:
            ReasoningResult with solution
        """
        # Add provided facts
        if facts:
            for fact in facts:
                self.add_fact(fact)

        # Add provided rules
        if rules:
            for name, premises, conclusion in rules:
                self.add_rule(name, premises, conclusion)

        # Try to prove the query
        return self.prove(query)

    def get_all_derivable(self) -> list[Proposition]:
        """Get all facts that can be derived from current knowledge."""
        return self._forward.infer(self.kb, None, self.config.max_inference_depth)

    def explain(self, fact: str) -> list[str]:
        """Explain how a fact was derived."""
        prop = self.kb.find_fact(fact)
        if not prop:
            return [f"Fact '{fact}' is not in the knowledge base"]

        explanation = []

        if "derived_from_rule" in prop.metadata:
            rule_id = prop.metadata["derived_from_rule"]
            rule = self.kb.get_rule(rule_id)
            if rule:
                explanation.append(f"Fact derived using rule '{rule.name}':")
                explanation.append(f"  If {', '.join(p.content for p in rule.premises)}")
                explanation.append(f"  Then {rule.conclusion.content}")

                # Explain premises recursively
                for premise in rule.premises:
                    sub_explanation = self.explain(premise.content)
                    explanation.extend(f"    {line}" for line in sub_explanation)
        else:
            explanation.append(f"'{fact}' is an axiom/given fact")

        return explanation


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: DeductiveReasoning | None = None


def get_deductive_reasoning(
    config: DeductiveConfig | None = None,
    kb: KnowledgeBase | None = None,
) -> DeductiveReasoning:
    """Get or create DeductiveReasoning instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = DeductiveReasoning(config=config, kb=kb)

    return _default_engine


def prove(
    goal: str,
    facts: list[str],
    rules: list[tuple[str, list[str], str]],
) -> ReasoningResult:
    """
    Prove a goal from facts and rules.

    Args:
        goal: The proposition to prove
        facts: Known facts
        rules: List of (name, premises, conclusion) tuples
    """
    engine = DeductiveReasoning()
    return engine.solve(goal, facts, rules)


def validate_argument(
    major_premise: str,
    minor_premise: str,
    conclusion: str,
) -> bool:
    """Validate a syllogistic argument."""
    engine = DeductiveReasoning()
    syllogism = engine.validate_syllogism(major_premise, minor_premise, conclusion)
    return syllogism.is_valid
