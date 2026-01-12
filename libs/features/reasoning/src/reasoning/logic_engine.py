"""
Formal Logic Engine

First-order logic, unification, resolution, and constraint satisfaction.
"""

import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from typing import Any

import structlog

from .models import (
    Constraint,
    CSPSolution,
    Formula,
    LogicEngineConfig,
    LogicalOperator,
    Predicate,
    ReasoningEvent,
    ReasoningEventType,
    ReasoningResult,
    ReasoningStrategy,
    Substitution,
    Term,
    TermType,
    UnificationResult,
)

logger = structlog.get_logger()


# =============================================================================
# Term and Formula Builders
# =============================================================================


def constant(name: str, value: Any = None) -> Term:
    """Create a constant term."""
    return Term(
        term_id=str(uuid.uuid4()),
        name=name,
        term_type=TermType.CONSTANT,
        value=value or name,
    )


def variable(name: str) -> Term:
    """Create a variable term."""
    return Term(
        term_id=str(uuid.uuid4()),
        name=name,
        term_type=TermType.VARIABLE,
    )


def function(name: str, *args: Term) -> Term:
    """Create a function term."""
    return Term(
        term_id=str(uuid.uuid4()),
        name=name,
        term_type=TermType.FUNCTION,
        arguments=list(args),
    )


def predicate(name: str, *args: Term, negated: bool = False) -> Predicate:
    """Create a predicate."""
    return Predicate(
        pred_id=str(uuid.uuid4()),
        name=name,
        arity=len(args),
        arguments=list(args),
        is_negated=negated,
    )


# =============================================================================
# Unification
# =============================================================================


class Unifier:
    """Unification algorithm for first-order logic."""

    def __init__(self, occurs_check: bool = True):
        self.occurs_check = occurs_check

    def unify(
        self,
        term1: Term | Predicate,
        term2: Term | Predicate,
    ) -> UnificationResult:
        """Unify two terms or predicates."""
        subst = Substitution(mappings={})
        result = self._unify(term1, term2, subst)

        if result is None:
            return UnificationResult(success=False)

        return UnificationResult(
            success=True,
            substitution=result,
            mgu=result,
        )

    def _unify(
        self,
        x: Term | Predicate,
        y: Term | Predicate,
        subst: Substitution,
    ) -> Substitution | None:
        """Internal unification with substitution."""
        if subst is None:
            return None

        # Handle predicates
        if isinstance(x, Predicate) and isinstance(y, Predicate):
            if x.name != y.name or x.arity != y.arity or x.is_negated != y.is_negated:
                return None

            for arg1, arg2 in zip(x.arguments, y.arguments):
                subst = self._unify(arg1, arg2, subst)
                if subst is None:
                    return None

            return subst

        # Handle terms
        if isinstance(x, Term) and isinstance(y, Term):
            x = self._apply_subst(x, subst)
            y = self._apply_subst(y, subst)

            if x.name == y.name and x.term_type == y.term_type:
                if x.term_type == TermType.FUNCTION:
                    if len(x.arguments) != len(y.arguments):
                        return None
                    for arg1, arg2 in zip(x.arguments, y.arguments):
                        subst = self._unify(arg1, arg2, subst)
                        if subst is None:
                            return None
                return subst

            if x.term_type == TermType.VARIABLE:
                return self._unify_var(x, y, subst)

            if y.term_type == TermType.VARIABLE:
                return self._unify_var(y, x, subst)

            return None

        return None

    def _unify_var(
        self,
        var: Term,
        x: Term,
        subst: Substitution,
    ) -> Substitution | None:
        """Unify a variable with a term."""
        if var.name in subst.mappings:
            return self._unify(subst.mappings[var.name], x, subst)

        if x.term_type == TermType.VARIABLE and x.name in subst.mappings:
            return self._unify(var, subst.mappings[x.name], subst)

        if self.occurs_check and self._occurs(var, x, subst):
            return None

        new_mappings = dict(subst.mappings)
        new_mappings[var.name] = x
        return Substitution(mappings=new_mappings)

    def _occurs(
        self,
        var: Term,
        x: Term,
        subst: Substitution,
    ) -> bool:
        """Check if var occurs in x (occurs check)."""
        x = self._apply_subst(x, subst)

        if x.term_type == TermType.VARIABLE:
            return var.name == x.name

        if x.term_type == TermType.FUNCTION:
            return any(self._occurs(var, arg, subst) for arg in x.arguments)

        return False

    def _apply_subst(self, term: Term, subst: Substitution) -> Term:
        """Apply substitution to a term."""
        if term.term_type == TermType.VARIABLE:
            if term.name in subst.mappings:
                return self._apply_subst(subst.mappings[term.name], subst)
            return term

        if term.term_type == TermType.FUNCTION:
            new_args = [self._apply_subst(arg, subst) for arg in term.arguments]
            return Term(
                term_id=term.term_id,
                name=term.name,
                term_type=TermType.FUNCTION,
                arguments=new_args,
            )

        return term


# =============================================================================
# Resolution
# =============================================================================


class Clause:
    """A clause (disjunction of literals)."""

    def __init__(self, literals: list[Predicate]):
        self.literals = literals
        self.clause_id = str(uuid.uuid4())

    def is_empty(self) -> bool:
        return len(self.literals) == 0

    def __repr__(self) -> str:
        if not self.literals:
            return "□"
        return " ∨ ".join(
            f"{'¬' if lit.is_negated else ''}{lit.name}({','.join(a.name for a in lit.arguments)})"
            for lit in self.literals
        )


class ResolutionProver:
    """Resolution-based theorem prover."""

    def __init__(self, config: LogicEngineConfig | None = None):
        self.config = config or LogicEngineConfig()
        self._unifier = Unifier(self.config.use_occurs_check)

    def resolve(
        self,
        clause1: Clause,
        clause2: Clause,
    ) -> list[Clause]:
        """Resolve two clauses."""
        resolvents = []

        for i, lit1 in enumerate(clause1.literals):
            for j, lit2 in enumerate(clause2.literals):
                # Check if literals are complementary
                if lit1.name == lit2.name and lit1.is_negated != lit2.is_negated:
                    # Try to unify
                    result = self._unifier.unify(lit1, lit2)

                    if result.success:
                        # Create resolvent
                        new_literals = []

                        for k, lit in enumerate(clause1.literals):
                            if k != i:
                                new_literals.append(self._apply_subst_pred(lit, result.mgu))

                        for k, lit in enumerate(clause2.literals):
                            if k != j:
                                new_lit = self._apply_subst_pred(lit, result.mgu)
                                if not any(self._predicates_equal(new_lit, l) for l in new_literals):
                                    new_literals.append(new_lit)

                        resolvents.append(Clause(new_literals))

        return resolvents

    def prove(
        self,
        clauses: list[Clause],
        goal: Clause,
    ) -> bool:
        """Prove goal using resolution refutation."""
        # Negate goal and add to clauses
        negated_goal = Clause([
            Predicate(
                pred_id=str(uuid.uuid4()),
                name=lit.name,
                arity=lit.arity,
                arguments=lit.arguments,
                is_negated=not lit.is_negated,
            )
            for lit in goal.literals
        ])

        all_clauses = clauses + [negated_goal]
        new_clauses: set[str] = set()

        for _ in range(self.config.max_resolution_steps):
            pairs = [(c1, c2) for i, c1 in enumerate(all_clauses)
                     for c2 in all_clauses[i + 1:]]

            for c1, c2 in pairs:
                resolvents = self.resolve(c1, c2)

                for resolvent in resolvents:
                    if resolvent.is_empty():
                        return True  # Derived contradiction

                    resolvent_str = repr(resolvent)
                    if resolvent_str not in new_clauses:
                        new_clauses.add(resolvent_str)
                        all_clauses.append(resolvent)

            if not new_clauses:
                break

        return False

    def _apply_subst_pred(self, pred: Predicate, subst: Substitution) -> Predicate:
        """Apply substitution to a predicate."""
        new_args = []
        for arg in pred.arguments:
            if arg.term_type == TermType.VARIABLE and arg.name in subst.mappings:
                new_args.append(subst.mappings[arg.name])
            else:
                new_args.append(arg)

        return Predicate(
            pred_id=str(uuid.uuid4()),
            name=pred.name,
            arity=pred.arity,
            arguments=new_args,
            is_negated=pred.is_negated,
        )

    def _predicates_equal(self, p1: Predicate, p2: Predicate) -> bool:
        """Check if two predicates are equal."""
        if p1.name != p2.name or p1.is_negated != p2.is_negated:
            return False
        if len(p1.arguments) != len(p2.arguments):
            return False
        return all(
            a1.name == a2.name and a1.term_type == a2.term_type
            for a1, a2 in zip(p1.arguments, p2.arguments)
        )


# =============================================================================
# Constraint Satisfaction
# =============================================================================


class CSPSolver:
    """Constraint Satisfaction Problem solver."""

    def __init__(self, config: LogicEngineConfig | None = None):
        self.config = config or LogicEngineConfig()
        self._variables: dict[str, list[Any]] = {}  # var -> domain
        self._constraints: list[Constraint] = []
        self._evaluators: dict[str, callable] = {}

    def add_variable(self, name: str, domain: list[Any]) -> None:
        """Add a variable with its domain."""
        self._variables[name] = domain

    def add_constraint(
        self,
        variables: list[str],
        relation: str,
        evaluator: callable | None = None,
    ) -> Constraint:
        """Add a constraint."""
        constraint = Constraint(
            constraint_id=str(uuid.uuid4()),
            variables=variables,
            relation=relation,
            evaluator=relation,
        )
        self._constraints.append(constraint)

        if evaluator:
            self._evaluators[relation] = evaluator

        return constraint

    def solve(self) -> list[CSPSolution]:
        """Solve the CSP using backtracking."""
        solutions = []
        assignment: dict[str, Any] = {}

        self._backtrack(assignment, solutions)

        return solutions

    def _backtrack(
        self,
        assignment: dict[str, Any],
        solutions: list[CSPSolution],
    ) -> bool:
        """Backtracking search."""
        if len(assignment) == len(self._variables):
            # Complete assignment
            solution = CSPSolution(
                solution_id=str(uuid.uuid4()),
                assignments=dict(assignment),
                is_complete=True,
                is_consistent=True,
            )
            solutions.append(solution)
            return True

        # Select unassigned variable
        unassigned = [v for v in self._variables if v not in assignment]
        var = self._select_variable(unassigned, assignment)

        for value in self._order_values(var, assignment):
            assignment[var] = value

            if self._is_consistent(assignment):
                self._backtrack(assignment, solutions)

            del assignment[var]

        return len(solutions) > 0

    def _select_variable(
        self,
        unassigned: list[str],
        assignment: dict[str, Any],
    ) -> str:
        """Select next variable (MRV heuristic)."""
        # Minimum Remaining Values
        return min(
            unassigned,
            key=lambda v: len(self._get_remaining_values(v, assignment)),
        )

    def _order_values(
        self,
        var: str,
        assignment: dict[str, Any],
    ) -> list[Any]:
        """Order values for a variable (LCV heuristic)."""
        return list(self._variables[var])

    def _get_remaining_values(
        self,
        var: str,
        assignment: dict[str, Any],
    ) -> list[Any]:
        """Get remaining valid values for a variable."""
        values = []
        for value in self._variables[var]:
            assignment[var] = value
            if self._is_consistent(assignment):
                values.append(value)
            del assignment[var]
        return values

    def _is_consistent(self, assignment: dict[str, Any]) -> bool:
        """Check if current assignment is consistent."""
        for constraint in self._constraints:
            # Check if all variables in constraint are assigned
            if not all(v in assignment for v in constraint.variables):
                continue

            # Evaluate constraint
            values = [assignment[v] for v in constraint.variables]

            evaluator = self._evaluators.get(constraint.relation)
            if evaluator:
                if not evaluator(*values):
                    return False
            else:
                # Built-in relations
                if constraint.relation == "!=":
                    if values[0] == values[1]:
                        return False
                elif constraint.relation == "==":
                    if values[0] != values[1]:
                        return False
                elif constraint.relation == "<":
                    if values[0] >= values[1]:
                        return False
                elif constraint.relation == ">":
                    if values[0] <= values[1]:
                        return False
                elif constraint.relation == "alldiff":
                    if len(values) != len(set(values)):
                        return False

        return True


# =============================================================================
# Logic Engine
# =============================================================================


class LogicEngine:
    """
    Formal logic engine.

    Provides first-order logic reasoning, unification,
    resolution theorem proving, and constraint satisfaction.
    """

    def __init__(self, config: LogicEngineConfig | None = None):
        self.config = config or LogicEngineConfig()
        self._unifier = Unifier(self.config.use_occurs_check)
        self._resolution = ResolutionProver(self.config)
        self._csp = CSPSolver(self.config)
        self._clauses: list[Clause] = []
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
        logger.debug("logic_engine_event", event_type=event_type.value, **event.details)

    def unify(
        self,
        term1: Term | Predicate,
        term2: Term | Predicate,
    ) -> UnificationResult:
        """Unify two terms or predicates."""
        return self._unifier.unify(term1, term2)

    def add_clause(self, literals: list[Predicate]) -> Clause:
        """Add a clause to the knowledge base."""
        clause = Clause(literals)
        self._clauses.append(clause)
        return clause

    def prove(self, goal: list[Predicate]) -> bool:
        """Prove a goal using resolution."""
        goal_clause = Clause(goal)
        return self._resolution.prove(self._clauses, goal_clause)

    def add_csp_variable(self, name: str, domain: list[Any]) -> None:
        """Add a CSP variable."""
        self._csp.add_variable(name, domain)

    def add_csp_constraint(
        self,
        variables: list[str],
        relation: str,
        evaluator: callable | None = None,
    ) -> None:
        """Add a CSP constraint."""
        self._csp.add_constraint(variables, relation, evaluator)

    def solve_csp(self) -> list[CSPSolution]:
        """Solve the CSP."""
        return self._csp.solve()

    def solve(
        self,
        query: str,
        facts: list[str] | None = None,
    ) -> ReasoningResult:
        """
        Solve a logic problem.

        Args:
            query: The query to prove
            facts: Optional facts to add

        Returns:
            ReasoningResult
        """
        start_time = datetime.now()
        self._events = []

        self._emit_event(ReasoningEventType.STARTED, {"query": query[:100]})

        # Parse and add facts (simplified)
        if facts:
            for fact in facts:
                # Simple parsing: "P(a, b)" format
                parts = fact.replace(")", "").split("(")
                if len(parts) == 2:
                    pred_name = parts[0].strip()
                    args = [constant(a.strip()) for a in parts[1].split(",")]
                    self.add_clause([predicate(pred_name, *args)])

        # Parse query
        query_clean = query.replace("?", "").strip()
        parts = query_clean.replace(")", "").split("(")

        if len(parts) == 2:
            pred_name = parts[0].strip()
            args = []
            for a in parts[1].split(","):
                a = a.strip()
                if a[0].isupper():
                    args.append(variable(a))
                else:
                    args.append(constant(a))

            goal = [predicate(pred_name, *args)]
            proven = self.prove(goal)
        else:
            proven = False

        if proven:
            self._emit_event(ReasoningEventType.SOLUTION_FOUND, {"query": query})
        else:
            self._emit_event(ReasoningEventType.FAILED, {"reason": "Could not prove"})

        end_time = datetime.now()
        self._emit_event(ReasoningEventType.COMPLETED, {"proven": proven})

        return ReasoningResult(
            result_id=str(uuid.uuid4()),
            problem=query,
            solution="Proven" if proven else "Not proven",
            strategy_used=ReasoningStrategy.DEDUCTIVE,
            confidence=1.0 if proven else 0.0,
            reasoning_trace=[
                f"Added {len(self._clauses)} clauses",
                f"Resolution proof: {'succeeded' if proven else 'failed'}",
            ],
            events=self._events,
            metadata={
                "clauses": len(self._clauses),
                "proven": proven,
            },
            duration_ms=(end_time - start_time).total_seconds() * 1000,
        )

    def clear(self) -> None:
        """Clear all clauses and CSP state."""
        self._clauses.clear()
        self._csp = CSPSolver(self.config)


# =============================================================================
# Factory Functions
# =============================================================================


_default_engine: LogicEngine | None = None


def get_logic_engine(
    config: LogicEngineConfig | None = None,
) -> LogicEngine:
    """Get or create LogicEngine instance."""
    global _default_engine

    if _default_engine is None or config is not None:
        _default_engine = LogicEngine(config=config)

    return _default_engine


def unify_terms(term1: Term, term2: Term) -> dict[str, Term] | None:
    """
    Unify two terms.

    Returns substitution mapping or None if unification fails.
    """
    engine = LogicEngine()
    result = engine.unify(term1, term2)

    if result.success:
        return result.mgu.mappings
    return None


def solve_constraints(
    variables: dict[str, list[Any]],
    constraints: list[tuple[list[str], str]],
) -> list[dict[str, Any]]:
    """
    Solve a constraint satisfaction problem.

    Args:
        variables: Variable name -> domain mapping
        constraints: List of (variable_list, relation) tuples

    Returns:
        List of solution assignments
    """
    engine = LogicEngine()

    for name, domain in variables.items():
        engine.add_csp_variable(name, domain)

    for var_list, relation in constraints:
        engine.add_csp_constraint(var_list, relation)

    solutions = engine.solve_csp()
    return [s.assignments for s in solutions]
