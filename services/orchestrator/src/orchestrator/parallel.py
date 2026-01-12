"""Parallelization patterns for multi-agent orchestration."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

import httpx

logger = logging.getLogger(__name__)


class ParallelStrategy(str, Enum):
    """Parallel execution strategies."""

    SECTIONING = "sectioning"  # Split task into subtasks for different agents
    VOTING = "voting"          # Multiple agents answer, select best
    FANOUT = "fanout"          # Broadcast to all, merge results


@dataclass
class SubTask:
    """A subtask for parallel execution."""

    agent_name: str
    message: str
    context: Optional[Dict] = None
    priority: int = 0


@dataclass
class AgentResponse:
    """Response from an agent."""

    agent_name: str
    response: str
    success: bool = True
    error: Optional[str] = None
    confidence: float = 1.0
    metadata: Dict = field(default_factory=dict)


@dataclass
class ParallelResult:
    """Result of parallel execution."""

    strategy: ParallelStrategy
    responses: List[AgentResponse]
    merged_response: Optional[str] = None
    selected_agent: Optional[str] = None
    execution_time: float = 0.0


class ResultMerger(ABC):
    """Abstract base for merging parallel results."""

    @abstractmethod
    async def merge(self, responses: List[AgentResponse]) -> str:
        """Merge multiple responses into one."""
        pass


class ConcatenationMerger(ResultMerger):
    """Simple concatenation of responses."""

    def __init__(self, separator: str = "\n\n---\n\n") -> None:
        self.separator = separator

    async def merge(self, responses: List[AgentResponse]) -> str:
        valid_responses = [r for r in responses if r.success]
        if not valid_responses:
            return "No valid responses received."

        parts = []
        for r in valid_responses:
            parts.append(f"**[{r.agent_name}]**\n{r.response}")

        return self.separator.join(parts)


class LLMMerger(ResultMerger):
    """Use LLM to intelligently merge responses."""

    def __init__(self, llm: Any = None) -> None:
        self.llm = llm

    async def merge(self, responses: List[AgentResponse]) -> str:
        if not self.llm:
            # Fallback to concatenation
            merger = ConcatenationMerger()
            return await merger.merge(responses)

        valid_responses = [r for r in responses if r.success]
        if not valid_responses:
            return "No valid responses received."

        if len(valid_responses) == 1:
            return valid_responses[0].response

        # Build prompt for LLM
        responses_text = "\n\n".join([
            f"[{r.agent_name}]: {r.response}"
            for r in valid_responses
        ])

        prompt = f"""Combine these responses from different AI agents into a single coherent answer.
Keep the best information from each response. Remove duplicates.

Responses:
{responses_text}

Combined answer:"""

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            return result.content
        except Exception as e:
            logger.error(f"LLM merge failed: {e}")
            merger = ConcatenationMerger()
            return await merger.merge(responses)


class VotingSelector:
    """Select best response using voting/scoring."""

    def __init__(self, llm: Any = None) -> None:
        self.llm = llm

    async def select_best(
        self,
        responses: List[AgentResponse],
        original_query: str,
    ) -> Tuple[AgentResponse, float]:
        """Select the best response.

        Returns:
            Tuple of (best_response, confidence)
        """
        valid_responses = [r for r in responses if r.success]

        if not valid_responses:
            return AgentResponse(
                agent_name="none",
                response="No valid responses",
                success=False,
            ), 0.0

        if len(valid_responses) == 1:
            return valid_responses[0], 1.0

        if self.llm:
            return await self._llm_vote(valid_responses, original_query)
        else:
            return await self._heuristic_vote(valid_responses)

    async def _llm_vote(
        self,
        responses: List[AgentResponse],
        original_query: str,
    ) -> Tuple[AgentResponse, float]:
        """Use LLM to vote for best response."""

        responses_text = "\n\n".join([
            f"[{i+1}. {r.agent_name}]: {r.response}"
            for i, r in enumerate(responses)
        ])

        prompt = f"""Given this question: "{original_query}"

And these responses from different agents:
{responses_text}

Which response (1, 2, 3, etc.) best answers the question?
Consider: accuracy, completeness, clarity, and relevance.

Return ONLY the number of the best response."""

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            choice = int(result.content.strip()) - 1

            if 0 <= choice < len(responses):
                return responses[choice], 0.9
        except Exception as e:
            logger.warning(f"LLM voting failed: {e}")

        return await self._heuristic_vote(responses)

    async def _heuristic_vote(
        self,
        responses: List[AgentResponse],
    ) -> Tuple[AgentResponse, float]:
        """Heuristic voting based on response quality."""

        def score_response(r: AgentResponse) -> float:
            score = r.confidence
            # Prefer longer, more detailed responses
            score += min(len(r.response) / 1000, 0.3)
            return score

        scored = [(r, score_response(r)) for r in responses]
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[0][0], scored[0][1]


class ParallelExecutor:
    """Executes parallel agent patterns."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        agents: Dict[str, Any],  # agent_name -> AgentStatus
        llm=None,
        timeout: float = 30.0,
    ):
        self.client = client
        self.agents = agents
        self.llm = llm
        self.timeout = timeout
        self.merger = LLMMerger(llm)
        self.voter = VotingSelector(llm)

    async def _call_agent(
        self,
        agent_name: str,
        message: str,
        session_id: str = "parallel",
        context: Optional[Dict] = None,
    ) -> AgentResponse:
        """Call a single agent."""
        agent = self.agents.get(agent_name)

        if not agent or not agent.healthy:
            return AgentResponse(
                agent_name=agent_name,
                response="",
                success=False,
                error=f"Agent {agent_name} not available",
            )

        try:
            response = await self.client.post(
                f"{agent.url}/chat",
                json={
                    "message": message,
                    "session_id": session_id,
                    "context": context or {},
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()

            return AgentResponse(
                agent_name=agent_name,
                response=data.get("response", ""),
                success=True,
                confidence=data.get("confidence", 1.0),
                metadata=data.get("metadata", {}),
            )

        except Exception as e:
            logger.error(f"Error calling agent {agent_name}: {e}")
            return AgentResponse(
                agent_name=agent_name,
                response="",
                success=False,
                error=str(e),
            )

    async def execute_sectioning(
        self,
        subtasks: List[SubTask],
        session_id: str = "parallel",
        merge: bool = True,
    ) -> ParallelResult:
        """Execute sectioning pattern - different agents handle different subtasks.

        Args:
            subtasks: List of subtasks with assigned agents
            session_id: Session ID
            merge: Whether to merge results

        Returns:
            ParallelResult with all responses
        """
        import time
        start_time = time.time()

        # Execute all subtasks in parallel
        tasks = [
            self._call_agent(
                st.agent_name,
                st.message,
                session_id,
                st.context,
            )
            for st in subtasks
        ]

        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        agent_responses = []
        for i, resp in enumerate(responses):
            if isinstance(resp, Exception):
                agent_responses.append(AgentResponse(
                    agent_name=subtasks[i].agent_name,
                    response="",
                    success=False,
                    error=str(resp),
                ))
            else:
                agent_responses.append(resp)

        # Merge if requested
        merged = None
        if merge:
            merged = await self.merger.merge(agent_responses)

        return ParallelResult(
            strategy=ParallelStrategy.SECTIONING,
            responses=agent_responses,
            merged_response=merged,
            execution_time=time.time() - start_time,
        )

    async def execute_voting(
        self,
        message: str,
        agent_names: List[str],
        session_id: str = "parallel",
        context: Optional[Dict] = None,
    ) -> ParallelResult:
        """Execute voting pattern - multiple agents answer, select best.

        Args:
            message: The query message
            agent_names: List of agents to query
            session_id: Session ID
            context: Additional context

        Returns:
            ParallelResult with selected best response
        """
        import time
        start_time = time.time()

        # Query all agents in parallel
        tasks = [
            self._call_agent(name, message, session_id, context)
            for name in agent_names
        ]

        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        agent_responses = []
        for i, resp in enumerate(responses):
            if isinstance(resp, Exception):
                agent_responses.append(AgentResponse(
                    agent_name=agent_names[i],
                    response="",
                    success=False,
                    error=str(resp),
                ))
            else:
                agent_responses.append(resp)

        # Vote for best
        best, confidence = await self.voter.select_best(agent_responses, message)

        return ParallelResult(
            strategy=ParallelStrategy.VOTING,
            responses=agent_responses,
            merged_response=best.response,
            selected_agent=best.agent_name,
            execution_time=time.time() - start_time,
        )

    async def execute_fanout(
        self,
        message: str,
        session_id: str = "parallel",
        context: Optional[Dict] = None,
        agent_filter: Optional[List[str]] = None,
    ) -> ParallelResult:
        """Execute fanout pattern - broadcast to all agents, merge results.

        Args:
            message: The query message
            session_id: Session ID
            context: Additional context
            agent_filter: Optional list of agents to include

        Returns:
            ParallelResult with merged response
        """
        import time
        start_time = time.time()

        # Get target agents
        if agent_filter:
            target_agents = [
                name for name in agent_filter
                if name in self.agents and self.agents[name].healthy
            ]
        else:
            target_agents = [
                name for name, status in self.agents.items()
                if status.healthy
            ]

        if not target_agents:
            return ParallelResult(
                strategy=ParallelStrategy.FANOUT,
                responses=[],
                merged_response="No healthy agents available",
                execution_time=time.time() - start_time,
            )

        # Query all agents in parallel
        tasks = [
            self._call_agent(name, message, session_id, context)
            for name in target_agents
        ]

        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        agent_responses = []
        for i, resp in enumerate(responses):
            if isinstance(resp, Exception):
                agent_responses.append(AgentResponse(
                    agent_name=target_agents[i],
                    response="",
                    success=False,
                    error=str(resp),
                ))
            else:
                agent_responses.append(resp)

        # Merge all responses
        merged = await self.merger.merge(agent_responses)

        return ParallelResult(
            strategy=ParallelStrategy.FANOUT,
            responses=agent_responses,
            merged_response=merged,
            execution_time=time.time() - start_time,
        )


class TaskDecomposer:
    """Decomposes complex tasks into subtasks for sectioning."""

    def __init__(self, llm: Any = None, agent_capabilities: Optional[Dict[str, List[str]]] = None) -> None:
        self.llm = llm
        self.agent_capabilities = agent_capabilities or {}

    async def decompose(
        self,
        message: str,
        available_agents: List[str],
    ) -> List[SubTask]:
        """Decompose a message into subtasks.

        Args:
            message: The complex task message
            available_agents: List of available agent names

        Returns:
            List of SubTasks
        """
        if not self.llm:
            # Without LLM, return single task to default agent
            return [SubTask(
                agent_name=available_agents[0] if available_agents else "tutor",
                message=message,
            )]

        # Build agent descriptions
        agent_desc = []
        for name in available_agents:
            caps = self.agent_capabilities.get(name, [])
            agent_desc.append(f"- {name}: {', '.join(caps) if caps else 'general'}")

        prompt = f"""Analyze this request and split it into subtasks for different agents.

Request: "{message}"

Available agents:
{chr(10).join(agent_desc)}

Return a JSON array of subtasks:
[{{"agent": "agent_name", "task": "specific subtask"}}]

If the task doesn't need splitting, return a single subtask.
Return ONLY valid JSON."""

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])

            import json
            # Try to parse JSON from response
            content = result.content.strip()
            # Handle markdown code blocks
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            tasks_data = json.loads(content)

            subtasks = []
            for item in tasks_data:
                agent = item.get("agent", available_agents[0])
                task = item.get("task", message)

                if agent in available_agents:
                    subtasks.append(SubTask(agent_name=agent, message=task))

            return subtasks if subtasks else [SubTask(
                agent_name=available_agents[0],
                message=message,
            )]

        except Exception as e:
            logger.warning(f"Task decomposition failed: {e}")
            return [SubTask(
                agent_name=available_agents[0] if available_agents else "tutor",
                message=message,
            )]
