"""Planning patterns for multi-step task execution."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from datetime import datetime

import httpx

logger = logging.getLogger(__name__)


class PlanningStrategy(str, Enum):
    """Planning strategies."""

    STATIC = "static"       # Create full plan, then execute
    DYNAMIC = "dynamic"     # Adjust plan during execution
    REACT = "react"         # Reason-Act-Observe loop


class StepStatus(str, Enum):
    """Status of a plan step."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    """A step in the plan."""

    id: str
    description: str
    agent: Optional[str] = None  # Agent to execute this step
    action: Optional[str] = None  # Action/tool to use
    inputs: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)  # Step IDs this depends on
    status: StepStatus = StepStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    can_parallelize: bool = False  # Can run in parallel with other steps


@dataclass
class Plan:
    """A plan with multiple steps."""

    id: str
    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    strategy: PlanningStrategy = PlanningStrategy.STATIC
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    status: str = "pending"
    current_step_index: int = 0

    def get_step(self, step_id: str) -> Optional[PlanStep]:
        """Get step by ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def get_pending_steps(self) -> List[PlanStep]:
        """Get all pending steps."""
        return [s for s in self.steps if s.status == StepStatus.PENDING]

    def get_ready_steps(self) -> List[PlanStep]:
        """Get steps ready to execute (dependencies met)."""
        ready = []
        completed_ids = {s.id for s in self.steps if s.status == StepStatus.COMPLETED}

        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            # Check if all dependencies are completed
            if all(dep in completed_ids for dep in step.dependencies):
                ready.append(step)

        return ready

    def is_complete(self) -> bool:
        """Check if plan is complete."""
        return all(
            s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
            for s in self.steps
        )

    def has_failed(self) -> bool:
        """Check if plan has failed."""
        return any(s.status == StepStatus.FAILED for s in self.steps)


@dataclass
class PlanningResult:
    """Result of planning execution."""

    plan: Plan
    final_result: str
    success: bool
    total_steps: int
    completed_steps: int
    failed_steps: int
    execution_time: float = 0.0


class Planner(ABC):
    """Abstract base for planners."""

    @abstractmethod
    async def create_plan(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> Plan:
        """Create a plan for the goal."""
        pass

    @abstractmethod
    async def execute_plan(
        self,
        plan: Plan,
        executor: Callable[[PlanStep], Awaitable[str]],
    ) -> PlanningResult:
        """Execute the plan."""
        pass


class StaticPlanner(Planner):
    """Static planner - creates full plan before execution."""

    PLANNING_PROMPT = """Analyze this goal and create a step-by-step plan.

Goal: {goal}

{context_info}

Create a detailed plan with specific, actionable steps.
Return the plan as a JSON array:
[
    {{
        "id": "step_1",
        "description": "What to do",
        "agent": "agent_name or null",
        "action": "specific action",
        "dependencies": [],
        "can_parallelize": false
    }},
    ...
]

Guidelines:
- Each step should be atomic and clear
- Include dependencies if a step requires previous results
- Mark steps that can run in parallel as can_parallelize: true
- Assign agents if known (tutor, research, writer, etc.)

Return ONLY valid JSON."""

    def __init__(self, llm: Any = None, available_agents: Optional[List[str]] = None) -> None:
        """Initialize static planner.

        Args:
            llm: LLM for plan generation
            available_agents: List of available agent names
        """
        self.llm = llm
        self.available_agents = available_agents or []

    async def create_plan(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> Plan:
        """Create a complete plan upfront."""
        import uuid

        plan_id = str(uuid.uuid4())[:8]

        if not self.llm:
            # Without LLM, create simple single-step plan
            return Plan(
                id=plan_id,
                goal=goal,
                steps=[
                    PlanStep(
                        id="step_1",
                        description=goal,
                        agent=self.available_agents[0] if self.available_agents else None,
                    )
                ],
                strategy=PlanningStrategy.STATIC,
            )

        # Build context info
        context_info = ""
        if context:
            context_info = f"Context: {context}\n"
        if self.available_agents:
            context_info += f"Available agents: {', '.join(self.available_agents)}\n"

        prompt = self.PLANNING_PROMPT.format(
            goal=goal,
            context_info=context_info,
        )

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])

            import json
            content = result.content.strip()

            # Handle markdown code blocks
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            steps_data = json.loads(content)

            steps = []
            for i, step_data in enumerate(steps_data):
                steps.append(PlanStep(
                    id=step_data.get("id", f"step_{i+1}"),
                    description=step_data.get("description", ""),
                    agent=step_data.get("agent"),
                    action=step_data.get("action"),
                    dependencies=step_data.get("dependencies", []),
                    can_parallelize=step_data.get("can_parallelize", False),
                ))

            return Plan(
                id=plan_id,
                goal=goal,
                steps=steps,
                strategy=PlanningStrategy.STATIC,
                context=context or {},
            )

        except Exception as e:
            logger.error(f"Plan creation failed: {e}")
            # Fallback to single step
            return Plan(
                id=plan_id,
                goal=goal,
                steps=[
                    PlanStep(
                        id="step_1",
                        description=goal,
                    )
                ],
                strategy=PlanningStrategy.STATIC,
            )

    async def execute_plan(
        self,
        plan: Plan,
        executor: Callable[[PlanStep], Awaitable[str]],
    ) -> PlanningResult:
        """Execute plan steps sequentially or in parallel."""
        import time
        start_time = time.time()

        results = []

        while not plan.is_complete() and not plan.has_failed():
            ready_steps = plan.get_ready_steps()

            if not ready_steps:
                break

            # Group parallelizable steps
            parallel_steps = [s for s in ready_steps if s.can_parallelize]
            sequential_steps = [s for s in ready_steps if not s.can_parallelize]

            # Execute parallel steps together
            if parallel_steps:
                for step in parallel_steps:
                    step.status = StepStatus.IN_PROGRESS
                    step.started_at = datetime.now()

                parallel_results = await asyncio.gather(
                    *[executor(step) for step in parallel_steps],
                    return_exceptions=True,
                )

                for step, result in zip(parallel_steps, parallel_results):
                    step.completed_at = datetime.now()
                    if isinstance(result, Exception):
                        step.status = StepStatus.FAILED
                        step.error = str(result)
                    else:
                        step.status = StepStatus.COMPLETED
                        step.result = result
                        results.append(result)

            # Execute sequential steps one by one
            for step in sequential_steps:
                step.status = StepStatus.IN_PROGRESS
                step.started_at = datetime.now()

                try:
                    result = await executor(step)
                    step.status = StepStatus.COMPLETED
                    step.result = result
                    results.append(result)
                except Exception as e:
                    step.status = StepStatus.FAILED
                    step.error = str(e)

                step.completed_at = datetime.now()

        # Compile final result
        completed = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
        failed = sum(1 for s in plan.steps if s.status == StepStatus.FAILED)

        plan.status = "completed" if plan.is_complete() else "failed"

        return PlanningResult(
            plan=plan,
            final_result="\n\n".join(results) if results else "No results",
            success=plan.is_complete() and not plan.has_failed(),
            total_steps=len(plan.steps),
            completed_steps=completed,
            failed_steps=failed,
            execution_time=time.time() - start_time,
        )


class DynamicPlanner(Planner):
    """Dynamic planner - adjusts plan during execution."""

    REPLAN_PROMPT = """The current plan needs adjustment based on execution results.

Original Goal: {goal}

Current Plan:
{current_plan}

Completed Steps:
{completed_steps}

Last Result: {last_result}

{issue}

Should we:
1. Continue with next step
2. Modify remaining steps
3. Add new steps
4. Skip some steps

Provide updated remaining steps as JSON array (same format as before).
If no changes needed, return the original remaining steps.

Return ONLY valid JSON array of steps."""

    def __init__(self, llm: Any = None, available_agents: Optional[List[str]] = None) -> None:
        """Initialize dynamic planner."""
        self.llm = llm
        self.available_agents = available_agents or []
        self.static_planner = StaticPlanner(llm, available_agents)

    async def create_plan(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> Plan:
        """Create initial plan (same as static)."""
        plan = await self.static_planner.create_plan(goal, context)
        plan.strategy = PlanningStrategy.DYNAMIC
        return plan

    async def _should_replan(
        self,
        plan: Plan,
        last_step: PlanStep,
        result: str,
    ) -> bool:
        """Determine if replanning is needed."""
        if not self.llm:
            return False

        # Check for failure or unexpected results
        if last_step.status == StepStatus.FAILED:
            return True

        # Use LLM to check if result suggests replanning
        prompt = f"""Based on this step result, should we adjust the remaining plan?

Step: {last_step.description}
Result: {result}
Remaining steps: {len(plan.get_pending_steps())}

Answer with just YES or NO."""

        try:
            response = await self.llm.generate([{"role": "user", "content": prompt}])
            return "YES" in response.content.upper()
        except Exception:
            return False

    async def _replan(
        self,
        plan: Plan,
        last_step: PlanStep,
        last_result: str,
        issue: str = "",
    ) -> None:
        """Adjust remaining plan steps."""
        if not self.llm:
            return

        # Build current state
        completed_info = "\n".join([
            f"- {s.description}: {s.result[:100] if s.result else 'No result'}..."
            for s in plan.steps if s.status == StepStatus.COMPLETED
        ])

        pending_info = "\n".join([
            f"- {s.id}: {s.description}"
            for s in plan.get_pending_steps()
        ])

        prompt = self.REPLAN_PROMPT.format(
            goal=plan.goal,
            current_plan=pending_info,
            completed_steps=completed_info,
            last_result=last_result[:500],
            issue=f"Issue: {issue}" if issue else "",
        )

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])

            import json
            content = result.content.strip()

            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            new_steps_data = json.loads(content)

            # Replace pending steps with new ones
            completed_steps = [s for s in plan.steps if s.status != StepStatus.PENDING]

            new_steps = []
            for i, step_data in enumerate(new_steps_data):
                new_steps.append(PlanStep(
                    id=step_data.get("id", f"step_{len(completed_steps)+i+1}"),
                    description=step_data.get("description", ""),
                    agent=step_data.get("agent"),
                    action=step_data.get("action"),
                    dependencies=step_data.get("dependencies", []),
                    can_parallelize=step_data.get("can_parallelize", False),
                ))

            plan.steps = completed_steps + new_steps
            logger.info(f"Replanned: {len(new_steps)} new steps")

        except Exception as e:
            logger.warning(f"Replanning failed: {e}")

    async def execute_plan(
        self,
        plan: Plan,
        executor: Callable[[PlanStep], Awaitable[str]],
    ) -> PlanningResult:
        """Execute with dynamic replanning."""
        import time
        start_time = time.time()

        results = []

        while not plan.is_complete() and not plan.has_failed():
            ready_steps = plan.get_ready_steps()

            if not ready_steps:
                break

            # Execute one step at a time for dynamic planning
            step = ready_steps[0]
            step.status = StepStatus.IN_PROGRESS
            step.started_at = datetime.now()

            try:
                result = await executor(step)
                step.status = StepStatus.COMPLETED
                step.result = result
                results.append(result)

                # Check if replanning needed
                if await self._should_replan(plan, step, result):
                    await self._replan(plan, step, result)

            except Exception as e:
                step.status = StepStatus.FAILED
                step.error = str(e)

                # Try to replan around failure
                await self._replan(plan, step, "", f"Step failed: {e}")

            step.completed_at = datetime.now()

        # Compile final result
        completed = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
        failed = sum(1 for s in plan.steps if s.status == StepStatus.FAILED)

        plan.status = "completed" if plan.is_complete() else "failed"

        return PlanningResult(
            plan=plan,
            final_result="\n\n".join(results) if results else "No results",
            success=plan.is_complete() and not plan.has_failed(),
            total_steps=len(plan.steps),
            completed_steps=completed,
            failed_steps=failed,
            execution_time=time.time() - start_time,
        )


class ReActPlanner(Planner):
    """ReAct planner - Reason, Act, Observe loop."""

    REACT_PROMPT = """You are solving a task step by step using the ReAct approach.

Task: {goal}

Previous Steps:
{history}

Current Observation: {observation}

Available Actions:
{actions}

Think about what to do next. Then decide on an action.

Respond in this format:
THOUGHT: Your reasoning about what to do next
ACTION: The action to take (or FINISH if done)
ACTION_INPUT: Input for the action (if any)

If the task is complete, use:
THOUGHT: The task is complete because...
ACTION: FINISH
ACTION_INPUT: Final answer/summary"""

    def __init__(
        self,
        llm=None,
        available_agents: List[str] = None,
        max_iterations: int = 10,
    ):
        """Initialize ReAct planner.

        Args:
            llm: LLM for reasoning
            available_agents: Available agent names
            max_iterations: Maximum reasoning iterations
        """
        self.llm = llm
        self.available_agents = available_agents or []
        self.max_iterations = max_iterations

    async def create_plan(
        self,
        goal: str,
        context: Optional[Dict] = None,
    ) -> Plan:
        """Create an initial empty plan (ReAct builds dynamically)."""
        import uuid

        return Plan(
            id=str(uuid.uuid4())[:8],
            goal=goal,
            steps=[],  # Steps are created during execution
            strategy=PlanningStrategy.REACT,
            context=context or {},
        )

    async def _reason(
        self,
        goal: str,
        history: List[Dict],
        observation: str,
        available_actions: List[str],
    ) -> Dict:
        """Perform one reasoning step."""
        if not self.llm:
            return {
                "thought": "No LLM available",
                "action": "FINISH",
                "action_input": observation,
            }

        # Format history
        history_text = ""
        for i, h in enumerate(history):
            history_text += f"\nStep {i+1}:\n"
            history_text += f"  Thought: {h.get('thought', '')}\n"
            history_text += f"  Action: {h.get('action', '')}\n"
            history_text += f"  Result: {h.get('result', '')[:200]}...\n"

        if not history_text:
            history_text = "None yet"

        # Format available actions
        actions_text = "\n".join([f"- {a}" for a in available_actions])
        actions_text += "\n- FINISH (when task is complete)"

        prompt = self.REACT_PROMPT.format(
            goal=goal,
            history=history_text,
            observation=observation or "No observation yet",
            actions=actions_text,
        )

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            content = result.content

            # Parse response
            thought = ""
            action = ""
            action_input = ""

            for line in content.split("\n"):
                line = line.strip()
                if line.startswith("THOUGHT:"):
                    thought = line[8:].strip()
                elif line.startswith("ACTION:"):
                    action = line[7:].strip()
                elif line.startswith("ACTION_INPUT:"):
                    action_input = line[13:].strip()

            return {
                "thought": thought,
                "action": action,
                "action_input": action_input,
            }

        except Exception as e:
            logger.error(f"ReAct reasoning failed: {e}")
            return {
                "thought": f"Error: {e}",
                "action": "FINISH",
                "action_input": "Failed to complete task",
            }

    async def execute_plan(
        self,
        plan: Plan,
        executor: Callable[[PlanStep], Awaitable[str]],
    ) -> PlanningResult:
        """Execute using ReAct loop."""
        import time
        import uuid
        start_time = time.time()

        history = []
        observation = ""
        results = []

        # Build available actions
        available_actions = []
        for agent in self.available_agents:
            available_actions.append(f"ASK_{agent.upper()}: Query the {agent} agent")
        available_actions.append("SEARCH: Search for information")
        available_actions.append("CALCULATE: Perform calculations")

        for iteration in range(self.max_iterations):
            # Reason
            decision = await self._reason(
                plan.goal,
                history,
                observation,
                available_actions,
            )

            thought = decision.get("thought", "")
            action = decision.get("action", "")
            action_input = decision.get("action_input", "")

            logger.info(f"ReAct iteration {iteration+1}: {action}")

            # Check for finish
            if action.upper() == "FINISH":
                results.append(action_input)
                break

            # Create step for this action
            step = PlanStep(
                id=f"react_{iteration+1}",
                description=f"{thought}\nAction: {action}",
                action=action,
                inputs={"input": action_input},
            )
            plan.steps.append(step)

            step.status = StepStatus.IN_PROGRESS
            step.started_at = datetime.now()

            # Execute action
            try:
                result = await executor(step)
                step.status = StepStatus.COMPLETED
                step.result = result
                observation = result
                results.append(result)

            except Exception as e:
                step.status = StepStatus.FAILED
                step.error = str(e)
                observation = f"Error: {e}"

            step.completed_at = datetime.now()

            # Add to history
            history.append({
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "result": observation,
            })

        # Compile final result
        completed = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
        failed = sum(1 for s in plan.steps if s.status == StepStatus.FAILED)

        plan.status = "completed"

        return PlanningResult(
            plan=plan,
            final_result=results[-1] if results else "No results",
            success=failed == 0,
            total_steps=len(plan.steps),
            completed_steps=completed,
            failed_steps=failed,
            execution_time=time.time() - start_time,
        )


class PlanningExecutor:
    """Executes plans using different strategies."""

    def __init__(
        self,
        llm=None,
        client: httpx.AsyncClient = None,
        agents: Dict[str, Any] = None,
        max_react_iterations: int = 10,
    ):
        """Initialize executor.

        Args:
            llm: LLM for planning
            client: HTTP client for agent calls
            agents: Available agents
            max_react_iterations: Max iterations for ReAct
        """
        self.llm = llm
        self.client = client
        self.agents = agents or {}

        available_agents = list(self.agents.keys())

        self.static_planner = StaticPlanner(llm, available_agents)
        self.dynamic_planner = DynamicPlanner(llm, available_agents)
        self.react_planner = ReActPlanner(llm, available_agents, max_react_iterations)

    async def _execute_step(self, step: PlanStep) -> str:
        """Execute a single plan step."""
        # Determine which agent to use
        agent_name = step.agent
        if not agent_name and self.agents:
            agent_name = list(self.agents.keys())[0]

        if not agent_name or agent_name not in self.agents:
            # No agent available, use LLM directly
            if self.llm:
                result = await self.llm.generate([
                    {"role": "user", "content": step.description}
                ])
                return result.content
            return f"Completed: {step.description}"

        # Call the agent
        agent = self.agents[agent_name]
        if not agent.healthy:
            raise RuntimeError(f"Agent {agent_name} is not healthy")

        try:
            response = await self.client.post(
                f"{agent.url}/chat",
                json={
                    "message": step.description,
                    "session_id": f"plan_{step.id}",
                    "context": step.inputs,
                },
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()
            return data.get("response", "No response")

        except Exception as e:
            logger.error(f"Step execution failed: {e}")
            raise

    async def plan_and_execute(
        self,
        goal: str,
        strategy: PlanningStrategy = PlanningStrategy.STATIC,
        context: Optional[Dict] = None,
    ) -> PlanningResult:
        """Create and execute a plan.

        Args:
            goal: The goal to achieve
            strategy: Planning strategy
            context: Additional context

        Returns:
            PlanningResult
        """
        # Select planner
        if strategy == PlanningStrategy.STATIC:
            planner = self.static_planner
        elif strategy == PlanningStrategy.DYNAMIC:
            planner = self.dynamic_planner
        elif strategy == PlanningStrategy.REACT:
            planner = self.react_planner
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Create plan
        logger.info(f"Creating {strategy.value} plan for: {goal[:50]}...")
        plan = await planner.create_plan(goal, context)
        logger.info(f"Plan created with {len(plan.steps)} steps")

        # Execute plan
        logger.info("Executing plan...")
        result = await planner.execute_plan(plan, self._execute_step)

        logger.info(
            f"Plan execution complete: {result.completed_steps}/{result.total_steps} steps, "
            f"success={result.success}"
        )

        return result

    async def create_plan_only(
        self,
        goal: str,
        strategy: PlanningStrategy = PlanningStrategy.STATIC,
        context: Optional[Dict] = None,
    ) -> Plan:
        """Create a plan without executing it.

        Args:
            goal: The goal to achieve
            strategy: Planning strategy
            context: Additional context

        Returns:
            Plan
        """
        if strategy == PlanningStrategy.STATIC:
            planner = self.static_planner
        elif strategy == PlanningStrategy.DYNAMIC:
            planner = self.dynamic_planner
        else:
            planner = self.react_planner

        return await planner.create_plan(goal, context)

    async def execute_existing_plan(
        self,
        plan: Plan,
    ) -> PlanningResult:
        """Execute an existing plan.

        Args:
            plan: The plan to execute

        Returns:
            PlanningResult
        """
        if plan.strategy == PlanningStrategy.STATIC:
            planner = self.static_planner
        elif plan.strategy == PlanningStrategy.DYNAMIC:
            planner = self.dynamic_planner
        else:
            planner = self.react_planner

        return await planner.execute_plan(plan, self._execute_step)
