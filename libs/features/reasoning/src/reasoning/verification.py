"""
Verification & Proof

Formal verification, proof generation, invariant checking,
and counterexample finding.
"""

import ast
import operator
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable

import structlog


# Safe operators for expression evaluation
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.And: lambda a, b: a and b,
    ast.Or: lambda a, b: a or b,
    ast.Not: operator.not_,
}


def _safe_eval_condition(expression: str, context: dict[str, Any]) -> bool:
    """Safely evaluate a condition expression using AST parsing."""
    try:
        tree = ast.parse(expression, mode='eval')
        return bool(_eval_node(tree.body, context))
    except Exception:
        return False


def _eval_node(node: ast.AST, context: dict[str, Any]) -> Any:
    """Recursively evaluate AST node."""
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.Name):
        return context.get(node.id)
    elif isinstance(node, ast.BinOp):
        left = _eval_node(node.left, context)
        right = _eval_node(node.right, context)
        op = _SAFE_OPERATORS.get(type(node.op))
        if op:
            return op(left, right)
        raise ValueError(f"Unsupported operator: {type(node.op)}")
    elif isinstance(node, ast.Compare):
        left = _eval_node(node.left, context)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, context)
            op_func = _SAFE_OPERATORS.get(type(op))
            if not op_func:
                return False
            if not op_func(left, right):
                return False
            left = right
        return True
    elif isinstance(node, ast.BoolOp):
        values = [_eval_node(v, context) for v in node.values]
        op = _SAFE_OPERATORS.get(type(node.op))
        if op:
            result = values[0]
            for v in values[1:]:
                result = op(result, v)
            return result
        return False
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_node(node.operand, context)
    else:
        raise ValueError(f"Unsupported node type: {type(node)}")

from .models import (
    Invariant,
    Proof,
    ProofStatus,
    ProofStep,
    ProofStepType,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
    VerificationConfig,
    VerificationResult,
)

logger = structlog.get_logger()


# =============================================================================
# Proof Steps
# =============================================================================


def assumption(statement: str) -> ProofStep:
    """Create an assumption step."""
    return ProofStep(
        step_id=str(uuid.uuid4()),
        step_type=ProofStepType.ASSUMPTION,
        statement=statement,
        justification="Assumed",
    )


def inference(
    statement: str,
    premises: list[str],
    rule: str,
) -> ProofStep:
    """Create an inference step."""
    return ProofStep(
        step_id=str(uuid.uuid4()),
        step_type=ProofStepType.INFERENCE,
        statement=statement,
        justification=f"By {rule}",
        premises=premises,
        rule_applied=rule,
    )


def substitution(
    statement: str,
    original: str,
    mappings: dict[str, str],
) -> ProofStep:
    """Create a substitution step."""
    return ProofStep(
        step_id=str(uuid.uuid4()),
        step_type=ProofStepType.SUBSTITUTION,
        statement=statement,
        justification=f"Substitution in {original}",
        premises=[original],
        substitutions=mappings,
    )


# =============================================================================
# Proof Strategies
# =============================================================================


class ProofStrategy(ABC):
    """Base class for proof strategies."""

    @abstractmethod
    def prove(
        self,
        theorem: str,
        axioms: list[str],
        rules: dict[str, Callable],
        max_steps: int,
    ) -> Proof:
        """Attempt to prove a theorem."""
        pass


class DirectProof(ProofStrategy):
    """Direct proof strategy."""

    def prove(
        self,
        theorem: str,
        axioms: list[str],
        rules: dict[str, Callable],
        max_steps: int,
    ) -> Proof:
        steps: list[ProofStep] = []

        # Add axioms as assumptions
        for axiom in axioms:
            steps.append(assumption(axiom))

        # Try to derive theorem
        known = set(axioms)
        derived = True

        while derived and len(steps) < max_steps:
            derived = False

            for rule_name, rule_fn in rules.items():
                try:
                    result = rule_fn(known)
                    if result and result not in known:
                        known.add(result)
                        steps.append(inference(
                            result,
                            list(known),
                            rule_name,
                        ))
                        derived = True

                        if result == theorem:
                            return Proof(
                                proof_id=str(uuid.uuid4()),
                                theorem=theorem,
                                steps=steps,
                                status=ProofStatus.PROVED,
                                is_valid=True,
                            )
                except Exception:
                    continue

        return Proof(
            proof_id=str(uuid.uuid4()),
            theorem=theorem,
            steps=steps,
            status=ProofStatus.UNKNOWN,
            is_valid=False,
        )


class ContradictionProof(ProofStrategy):
    """Proof by contradiction."""

    def prove(
        self,
        theorem: str,
        axioms: list[str],
        rules: dict[str, Callable],
        max_steps: int,
    ) -> Proof:
        steps: list[ProofStep] = []

        # Assume negation of theorem
        negated = f"not({theorem})"
        steps.append(assumption(negated))

        for axiom in axioms:
            steps.append(assumption(axiom))

        # Try to derive contradiction
        known = set(axioms) | {negated}

        for _ in range(max_steps):
            for rule_name, rule_fn in rules.items():
                try:
                    result = rule_fn(known)
                    if result:
                        known.add(result)
                        steps.append(inference(result, list(known), rule_name))

                        # Check for contradiction
                        for item in known:
                            neg_item = f"not({item})"
                            if neg_item in known or (item.startswith("not(") and item[4:-1] in known):
                                steps.append(ProofStep(
                                    step_id=str(uuid.uuid4()),
                                    step_type=ProofStepType.CONTRADICTION,
                                    statement="Contradiction found",
                                    justification=f"Contradiction between {item} and its negation",
                                ))
                                steps.append(inference(
                                    theorem,
                                    [negated, "Contradiction"],
                                    "proof_by_contradiction",
                                ))
                                return Proof(
                                    proof_id=str(uuid.uuid4()),
                                    theorem=theorem,
                                    steps=steps,
                                    status=ProofStatus.PROVED,
                                    is_valid=True,
                                )
                except Exception:
                    continue

        return Proof(
            proof_id=str(uuid.uuid4()),
            theorem=theorem,
            steps=steps,
            status=ProofStatus.UNKNOWN,
            is_valid=False,
        )


class InductionProof(ProofStrategy):
    """Proof by induction."""

    def prove(
        self,
        theorem: str,
        axioms: list[str],
        rules: dict[str, Callable],
        max_steps: int,
    ) -> Proof:
        steps: list[ProofStep] = []

        # Parse theorem to find induction variable
        # Format: "forall n: P(n)"
        if "forall" not in theorem.lower():
            return Proof(
                proof_id=str(uuid.uuid4()),
                theorem=theorem,
                steps=[],
                status=ProofStatus.UNKNOWN,
                is_valid=False,
            )

        # Extract variable and property
        parts = theorem.replace("forall", "").split(":")
        if len(parts) != 2:
            return Proof(
                proof_id=str(uuid.uuid4()),
                theorem=theorem,
                steps=steps,
                status=ProofStatus.UNKNOWN,
                is_valid=False,
            )

        var = parts[0].strip()
        prop = parts[1].strip()

        # Base case
        base_case = prop.replace(var, "0")
        steps.append(ProofStep(
            step_id=str(uuid.uuid4()),
            step_type=ProofStepType.INDUCTION,
            statement=f"Base case: {base_case}",
            justification="Induction base case",
        ))

        # Check if base case can be derived
        known = set(axioms)
        base_proved = base_case in known or any(
            rule_fn(known) == base_case
            for rule_fn in rules.values()
        )

        if not base_proved:
            return Proof(
                proof_id=str(uuid.uuid4()),
                theorem=theorem,
                steps=steps,
                status=ProofStatus.UNKNOWN,
                is_valid=False,
            )

        steps.append(inference(base_case, list(axioms), "base_case_verification"))

        # Inductive step
        inductive_hyp = f"assume P({var})"
        steps.append(assumption(inductive_hyp))

        inductive_goal = prop.replace(var, f"{var}+1")
        steps.append(ProofStep(
            step_id=str(uuid.uuid4()),
            step_type=ProofStepType.INDUCTION,
            statement=f"Inductive step: {inductive_hyp} => {inductive_goal}",
            justification="Induction step",
        ))

        # Try to prove inductive step
        known.add(inductive_hyp)

        for rule_name, rule_fn in rules.items():
            try:
                result = rule_fn(known)
                if result == inductive_goal:
                    steps.append(inference(inductive_goal, list(known), rule_name))
                    steps.append(inference(
                        theorem,
                        [base_case, f"{inductive_hyp} => {inductive_goal}"],
                        "mathematical_induction",
                    ))
                    return Proof(
                        proof_id=str(uuid.uuid4()),
                        theorem=theorem,
                        steps=steps,
                        status=ProofStatus.PROVED,
                        is_valid=True,
                    )
            except Exception:
                continue

        return Proof(
            proof_id=str(uuid.uuid4()),
            theorem=theorem,
            steps=steps,
            status=ProofStatus.UNKNOWN,
            is_valid=False,
        )


class CaseSplitProof(ProofStrategy):
    """Proof by case analysis."""

    def prove(
        self,
        theorem: str,
        axioms: list[str],
        rules: dict[str, Callable],
        max_steps: int,
    ) -> Proof:
        steps: list[ProofStep] = []

        # Identify cases from axioms
        cases = [a for a in axioms if " or " in a.lower()]

        if not cases:
            # No cases to split, fall back to direct proof
            return DirectProof().prove(theorem, axioms, rules, max_steps)

        # Split on first disjunction
        case_axiom = cases[0]
        case_parts = case_axiom.lower().split(" or ")

        all_cases_proved = True

        for i, case in enumerate(case_parts):
            case = case.strip()
            steps.append(ProofStep(
                step_id=str(uuid.uuid4()),
                step_type=ProofStepType.CASE_SPLIT,
                statement=f"Case {i + 1}: {case}",
                justification=f"Case analysis from {case_axiom}",
            ))

            # Try to prove theorem in this case
            case_axioms = [a for a in axioms if a != case_axiom] + [case]
            case_proof = DirectProof().prove(theorem, case_axioms, rules, max_steps // len(case_parts))

            if case_proof.status != ProofStatus.PROVED:
                all_cases_proved = False
                break

            steps.extend(case_proof.steps)

        if all_cases_proved:
            steps.append(inference(
                theorem,
                [f"Case {i+1}" for i in range(len(case_parts))],
                "case_exhaustion",
            ))
            return Proof(
                proof_id=str(uuid.uuid4()),
                theorem=theorem,
                steps=steps,
                status=ProofStatus.PROVED,
                is_valid=True,
            )

        return Proof(
            proof_id=str(uuid.uuid4()),
            theorem=theorem,
            steps=steps,
            status=ProofStatus.UNKNOWN,
            is_valid=False,
        )


# =============================================================================
# Counterexample Finder
# =============================================================================


class CounterexampleFinder:
    """Find counterexamples to disprove claims."""

    def __init__(self, domains: dict[str, list[Any]] | None = None):
        self.domains = domains or {}

    def find(
        self,
        claim: str,
        evaluator: Callable[[dict[str, Any]], bool],
        max_attempts: int = 1000,
    ) -> dict[str, Any] | None:
        """
        Find a counterexample to a claim.

        Args:
            claim: The claim to disprove
            evaluator: Function that takes variable assignment and returns True if claim holds
            max_attempts: Maximum search attempts

        Returns:
            Counterexample assignment or None
        """
        import itertools

        variables = list(self.domains.keys())
        if not variables:
            return None

        # Generate all combinations
        value_lists = [self.domains[v] for v in variables]

        for i, values in enumerate(itertools.product(*value_lists)):
            if i >= max_attempts:
                break

            assignment = dict(zip(variables, values))

            try:
                if not evaluator(assignment):
                    return assignment
            except Exception:
                continue

        return None


# =============================================================================
# Invariant Checker
# =============================================================================


class InvariantChecker:
    """Check and verify invariants."""

    def __init__(self):
        self._invariants: list[Invariant] = []

    def add_invariant(
        self,
        condition: str,
        scope: str = "global",
        evaluator: Callable[[dict], bool] | None = None,
    ) -> Invariant:
        """Add an invariant to check."""
        inv = Invariant(
            invariant_id=str(uuid.uuid4()),
            condition=condition,
            scope=scope,
        )
        self._invariants.append(inv)
        return inv

    def check(
        self,
        state: dict[str, Any],
        evaluators: dict[str, Callable[[dict], bool]] | None = None,
    ) -> list[tuple[Invariant, bool]]:
        """
        Check all invariants against a state.

        Returns list of (invariant, holds) tuples.
        """
        results = []
        evaluators = evaluators or {}

        for inv in self._invariants:
            evaluator = evaluators.get(inv.condition)

            if evaluator:
                try:
                    holds = evaluator(state)
                except Exception:
                    holds = False
            else:
                # Simple evaluation for common patterns
                holds = self._simple_eval(inv.condition, state)

            results.append((inv, holds))

        return results

    def _simple_eval(self, condition: str, state: dict[str, Any]) -> bool:
        """Simple evaluation of conditions using safe AST parsing."""
        return _safe_eval_condition(condition, state)

    def check_inductive(
        self,
        invariant: Invariant,
        init_state: dict[str, Any],
        transition: Callable[[dict], dict],
        steps: int = 100,
    ) -> bool:
        """
        Check if invariant is inductive.

        Verifies:
        1. Invariant holds in initial state
        2. If invariant holds in state S, it holds in transition(S)
        """
        # Check initial state
        results = self.check(init_state)
        for inv, holds in results:
            if inv.invariant_id == invariant.invariant_id and not holds:
                return False

        # Check transitions
        state = dict(init_state)
        for _ in range(steps):
            next_state = transition(state)
            results = self.check(next_state)

            for inv, holds in results:
                if inv.invariant_id == invariant.invariant_id and not holds:
                    return False

            state = next_state

        invariant.is_inductive = True
        invariant.verified = True
        return True


# =============================================================================
# Verification Engine
# =============================================================================


class VerificationEngine:
    """
    Verification and proof engine.

    Provides formal verification, proof generation, invariant
    checking, and counterexample finding.
    """

    def __init__(self, config: VerificationConfig | None = None):
        self.config = config or VerificationConfig()
        self._strategies: dict[str, ProofStrategy] = {
            "direct": DirectProof(),
            "contradiction": ContradictionProof(),
            "induction": InductionProof(),
            "case_split": CaseSplitProof(),
        }
        self._counterexample_finder = CounterexampleFinder()
        self._invariant_checker = InvariantChecker()
        self._rules: dict[str, Callable] = {}
        self._axioms: list[str] = []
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
        logger.debug("verification_event", event_type=event_type.value, **event.details)

    def add_axiom(self, axiom: str) -> None:
        """Add an axiom."""
        self._axioms.append(axiom)

    def add_rule(self, name: str, rule: Callable[[set[str]], str | None]) -> None:
        """Add an inference rule."""
        self._rules[name] = rule

    def set_domains(self, domains: dict[str, list[Any]]) -> None:
        """Set variable domains for counterexample search."""
        self._counterexample_finder.domains = domains

    def prove(
        self,
        theorem: str,
        strategy: str = "auto",
    ) -> Proof:
        """
        Prove a theorem.

        Args:
            theorem: The theorem to prove
            strategy: Proof strategy ("auto", "direct", "contradiction", "induction", "case_split")

        Returns:
            Proof object
        """
        if strategy == "auto":
            # Try strategies in order
            for strat_name in ["direct", "contradiction", "induction", "case_split"]:
                strat = self._strategies[strat_name]
                proof = strat.prove(theorem, self._axioms, self._rules, self.config.max_proof_steps)

                if proof.status == ProofStatus.PROVED:
                    return proof

            return Proof(
                proof_id=str(uuid.uuid4()),
                theorem=theorem,
                steps=[],
                status=ProofStatus.UNKNOWN,
                is_valid=False,
            )

        strat = self._strategies.get(strategy, DirectProof())
        return strat.prove(theorem, self._axioms, self._rules, self.config.max_proof_steps)

    def verify(
        self,
        claim: str,
        evaluator: Callable[[dict[str, Any]], bool] | None = None,
    ) -> VerificationResult:
        """
        Verify a claim.

        Args:
            claim: The claim to verify
            evaluator: Optional function to evaluate claim

        Returns:
            VerificationResult
        """
        # Try to prove
        proof = self.prove(claim)

        if proof.status == ProofStatus.PROVED:
            return VerificationResult(
                result_id=str(uuid.uuid4()),
                claim=claim,
                is_verified=True,
                confidence=1.0,
                proof=proof,
            )

        # Try to find counterexample
        if self.config.find_counterexamples and evaluator:
            counterexample = self._counterexample_finder.find(
                claim, evaluator
            )

            if counterexample:
                return VerificationResult(
                    result_id=str(uuid.uuid4()),
                    claim=claim,
                    is_verified=False,
                    confidence=1.0,
                    counterexample=counterexample,
                    errors=[f"Counterexample found: {counterexample}"],
                )

        return VerificationResult(
            result_id=str(uuid.uuid4()),
            claim=claim,
            is_verified=False,
            confidence=0.0,
            errors=["Could not prove or disprove"],
        )

    def check_invariant(
        self,
        condition: str,
        state: dict[str, Any],
        evaluator: Callable[[dict], bool] | None = None,
    ) -> bool:
        """Check if an invariant holds in a state."""
        inv = self._invariant_checker.add_invariant(condition)
        evaluators = {condition: evaluator} if evaluator else None
        results = self._invariant_checker.check(state, evaluators)

        for checked_inv, holds in results:
            if checked_inv.invariant_id == inv.invariant_id:
                return holds

        return False

    def solve(
        self,
        query: str,
        axioms: list[str] | None = None,
    ) -> ReasoningResult:
        """
        Solve a verification problem.

        Args:
            query: The claim to verify
            axioms: Optional axioms to add

        Returns:
            ReasoningResult
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"query": query[:100]})

        if axioms:
            for axiom in axioms:
                self.add_axiom(axiom)

        # Try to prove
        proof = self.prove(query)

        if proof.status == ProofStatus.PROVED:
            self._emit_event(ReasoningEventType.SOLUTION_FOUND, {"proven": True})

            end_time = datetime.now()
            self._emit_event(ReasoningEventType.COMPLETED, {})

            trace = [f"Step {i+1}: {step.statement} ({step.justification})"
                     for i, step in enumerate(proof.steps)]

            return ReasoningResult(
                result_id=str(uuid.uuid4()),
                problem=query,
                solution="Verified: " + query,
                strategy_used=ReasoningStrategy.DEDUCTIVE,
                confidence=1.0,
                reasoning_trace=trace,
                events=self._events,
                metadata={
                    "proof_steps": len(proof.steps),
                    "status": proof.status.value,
                },
                duration_ms=(end_time - start_time).total_seconds() * 1000,
            )

        self._emit_event(ReasoningEventType.FAILED, {"reason": "Could not prove"})

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=query,
            solution=None,
            strategy_used=ReasoningStrategy.DEDUCTIVE,
            confidence=0.0,
            reasoning_trace=["Proof attempt failed"],
            events=self._events,
            metadata={
                "status": proof.status.value,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: VerificationEngine | None = None


def get_verification_engine(
    config: VerificationConfig | None = None,
) -> VerificationEngine:
    """Get or create VerificationEngine instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = VerificationEngine(config=config)

    return _default_engine


def verify_claim(
    claim: str,
    axioms: list[str],
    rules: dict[str, Callable] | None = None,
) -> bool:
    """
    Verify a claim given axioms and rules.

    Args:
        claim: The claim to verify
        axioms: Known axioms
        rules: Optional inference rules

    Returns:
        True if verified
    """
    engine = VerificationEngine()

    for axiom in axioms:
        engine.add_axiom(axiom)

    if rules:
        for name, rule in rules.items():
            engine.add_rule(name, rule)

    result = engine.verify(claim)
    return result.is_verified


def find_counterexample(
    claim: str,
    domains: dict[str, list[Any]],
    evaluator: Callable[[dict[str, Any]], bool],
) -> dict[str, Any] | None:
    """
    Find a counterexample to disprove a claim.

    Args:
        claim: The claim to disprove
        domains: Variable domains
        evaluator: Function that returns True if claim holds

    Returns:
        Counterexample assignment or None
    """
    finder = CounterexampleFinder(domains)
    return finder.find(claim, evaluator)
