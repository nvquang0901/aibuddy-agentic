"""Reflection patterns for improving agent responses."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

import httpx

logger = logging.getLogger(__name__)


class ReflectionStrategy(str, Enum):
    """Reflection strategies."""

    SELF = "self"           # Agent reviews its own output
    CRITIC = "critic"       # Separate critic agent reviews
    ITERATIVE = "iterative" # Multiple rounds of refinement


@dataclass
class Critique:
    """Critique of a response."""

    score: float  # 0.0 - 1.0
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    is_acceptable: bool = False
    reasoning: str = ""


@dataclass
class ReflectionResult:
    """Result of reflection process."""

    original_response: str
    final_response: str
    critiques: List[Critique] = field(default_factory=list)
    iterations: int = 0
    improved: bool = False
    strategy: ReflectionStrategy = ReflectionStrategy.SELF


class Reflector(ABC):
    """Abstract base for reflection."""

    @abstractmethod
    async def critique(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> Critique:
        """Critique a response."""
        pass

    @abstractmethod
    async def improve(
        self,
        query: str,
        response: str,
        critique: Critique,
        context: Optional[Dict] = None,
    ) -> str:
        """Improve response based on critique."""
        pass


class SelfReflector(Reflector):
    """Self-reflection - agent critiques its own output."""

    CRITIQUE_PROMPT = """You are a critical reviewer. Analyze this response and provide feedback.

Original Question: {query}

Response to Review:
{response}

Evaluate the response on these criteria:
1. Accuracy - Is the information correct?
2. Completeness - Does it fully answer the question?
3. Clarity - Is it easy to understand?
4. Relevance - Does it stay on topic?

Provide your critique in this exact JSON format:
{{
    "score": 0.0-1.0,
    "issues": ["issue1", "issue2"],
    "suggestions": ["suggestion1", "suggestion2"],
    "is_acceptable": true/false,
    "reasoning": "Brief explanation"
}}

Be strict but fair. Only mark as acceptable if score >= 0.8."""

    IMPROVE_PROMPT = """You are an expert at improving responses. Given the original question,
the current response, and the critique, provide an improved response.

Original Question: {query}

Current Response:
{response}

Critique:
- Issues: {issues}
- Suggestions: {suggestions}
- Reasoning: {reasoning}

Provide an IMPROVED response that addresses all the issues and incorporates the suggestions.
Do not mention that this is an improved version - just provide the better response."""

    def __init__(self, llm: Any = None) -> None:
        """Initialize self-reflector.

        Args:
            llm: LLM client for reflection
        """
        self.llm = llm

    async def critique(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> Critique:
        """Self-critique a response."""
        if not self.llm:
            # Without LLM, assume acceptable
            return Critique(score=0.8, is_acceptable=True)

        prompt = self.CRITIQUE_PROMPT.format(query=query, response=response)

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])

            # Parse JSON from response
            import json
            content = result.content.strip()

            # Handle markdown code blocks
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            data = json.loads(content)

            return Critique(
                score=float(data.get("score", 0.5)),
                issues=data.get("issues", []),
                suggestions=data.get("suggestions", []),
                is_acceptable=data.get("is_acceptable", False),
                reasoning=data.get("reasoning", ""),
            )

        except Exception as e:
            logger.warning(f"Self-critique failed: {e}")
            return Critique(score=0.5, is_acceptable=False, reasoning=str(e))

    async def improve(
        self,
        query: str,
        response: str,
        critique: Critique,
        context: Optional[Dict] = None,
    ) -> str:
        """Improve response based on self-critique."""
        if not self.llm:
            return response

        prompt = self.IMPROVE_PROMPT.format(
            query=query,
            response=response,
            issues=", ".join(critique.issues),
            suggestions=", ".join(critique.suggestions),
            reasoning=critique.reasoning,
        )

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            return result.content.strip()
        except Exception as e:
            logger.error(f"Self-improvement failed: {e}")
            return response


class CriticAgent(Reflector):
    """Critic agent - separate agent reviews responses."""

    CRITIC_SYSTEM_PROMPT = """You are a specialized Critic Agent. Your role is to:
1. Carefully analyze responses for accuracy, completeness, and quality
2. Identify specific issues and areas for improvement
3. Provide actionable suggestions
4. Be constructive but thorough

You specialize in reviewing {domain} content."""

    CRITIQUE_PROMPT = """Review this response to the given question.

Question: {query}

Response:
{response}

Provide your critique as JSON:
{{
    "score": 0.0-1.0,
    "issues": ["specific issue 1", "specific issue 2"],
    "suggestions": ["actionable suggestion 1", "actionable suggestion 2"],
    "is_acceptable": true/false,
    "reasoning": "Your detailed reasoning"
}}"""

    def __init__(
        self,
        llm=None,
        domain: str = "general",
        strictness: float = 0.8,
    ):
        """Initialize critic agent.

        Args:
            llm: LLM client
            domain: Domain specialty (e.g., "code", "education", "writing")
            strictness: Threshold for acceptance (0.0-1.0)
        """
        self.llm = llm
        self.domain = domain
        self.strictness = strictness
        self.system_prompt = self.CRITIC_SYSTEM_PROMPT.format(domain=domain)

    async def critique(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> Critique:
        """Critique using critic agent."""
        if not self.llm:
            return Critique(score=0.8, is_acceptable=True)

        prompt = self.CRITIQUE_PROMPT.format(query=query, response=response)

        try:
            result = await self.llm.generate([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ])

            import json
            content = result.content.strip()

            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            data = json.loads(content)

            # Apply strictness threshold
            score = float(data.get("score", 0.5))
            is_acceptable = score >= self.strictness

            return Critique(
                score=score,
                issues=data.get("issues", []),
                suggestions=data.get("suggestions", []),
                is_acceptable=is_acceptable,
                reasoning=data.get("reasoning", ""),
            )

        except Exception as e:
            logger.warning(f"Critic failed: {e}")
            return Critique(score=0.5, is_acceptable=False, reasoning=str(e))

    async def improve(
        self,
        query: str,
        response: str,
        critique: Critique,
        context: Optional[Dict] = None,
    ) -> str:
        """Request improvement from original agent (via LLM)."""
        if not self.llm:
            return response

        prompt = f"""Based on the critic's feedback, improve this response.

Original Question: {query}

Current Response:
{response}

Critic's Feedback:
- Score: {critique.score}
- Issues: {', '.join(critique.issues)}
- Suggestions: {', '.join(critique.suggestions)}
- Reasoning: {critique.reasoning}

Provide an improved response that addresses all feedback."""

        try:
            result = await self.llm.generate([{"role": "user", "content": prompt}])
            return result.content.strip()
        except Exception as e:
            logger.error(f"Improvement failed: {e}")
            return response


class ExternalCriticAgent(Reflector):
    """Critic agent that calls an external agent service."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        critic_url: str,
        strictness: float = 0.8,
    ):
        """Initialize external critic.

        Args:
            client: HTTP client
            critic_url: URL of the critic agent service
            strictness: Acceptance threshold
        """
        self.client = client
        self.critic_url = critic_url
        self.strictness = strictness

    async def critique(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> Critique:
        """Get critique from external agent."""
        try:
            result = await self.client.post(
                f"{self.critic_url}/critique",
                json={
                    "query": query,
                    "response": response,
                    "context": context or {},
                },
                timeout=30.0,
            )
            result.raise_for_status()
            data = result.json()

            score = float(data.get("score", 0.5))

            return Critique(
                score=score,
                issues=data.get("issues", []),
                suggestions=data.get("suggestions", []),
                is_acceptable=score >= self.strictness,
                reasoning=data.get("reasoning", ""),
            )

        except Exception as e:
            logger.error(f"External critic failed: {e}")
            return Critique(score=0.5, is_acceptable=False, reasoning=str(e))

    async def improve(
        self,
        query: str,
        response: str,
        critique: Critique,
        context: Optional[Dict] = None,
    ) -> str:
        """Request improvement from external agent."""
        try:
            result = await self.client.post(
                f"{self.critic_url}/improve",
                json={
                    "query": query,
                    "response": response,
                    "critique": {
                        "score": critique.score,
                        "issues": critique.issues,
                        "suggestions": critique.suggestions,
                        "reasoning": critique.reasoning,
                    },
                    "context": context or {},
                },
                timeout=30.0,
            )
            result.raise_for_status()
            data = result.json()
            return data.get("improved_response", response)

        except Exception as e:
            logger.error(f"External improvement failed: {e}")
            return response


class ReflectionExecutor:
    """Executes reflection patterns."""

    def __init__(
        self,
        llm=None,
        max_iterations: int = 3,
        min_score: float = 0.8,
    ):
        """Initialize executor.

        Args:
            llm: LLM client for reflection
            max_iterations: Maximum refinement iterations
            min_score: Minimum acceptable score
        """
        self.llm = llm
        self.max_iterations = max_iterations
        self.min_score = min_score
        self.self_reflector = SelfReflector(llm)
        self.critic_agent = CriticAgent(llm)

    async def reflect_self(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> ReflectionResult:
        """Execute self-reflection pattern."""
        critiques = []
        current_response = response
        improved = False

        for i in range(self.max_iterations):
            # Critique current response
            critique = await self.self_reflector.critique(
                query, current_response, context
            )
            critiques.append(critique)

            logger.info(f"Self-reflection iteration {i+1}: score={critique.score:.2f}")

            if critique.is_acceptable:
                break

            # Improve if not acceptable
            current_response = await self.self_reflector.improve(
                query, current_response, critique, context
            )
            improved = True

        return ReflectionResult(
            original_response=response,
            final_response=current_response,
            critiques=critiques,
            iterations=len(critiques),
            improved=improved,
            strategy=ReflectionStrategy.SELF,
        )

    async def reflect_critic(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
        domain: str = "general",
    ) -> ReflectionResult:
        """Execute critic agent pattern."""
        # Create domain-specific critic
        critic = CriticAgent(self.llm, domain=domain, strictness=self.min_score)

        critiques = []
        current_response = response
        improved = False

        for i in range(self.max_iterations):
            # Get critique from critic agent
            critique = await critic.critique(query, current_response, context)
            critiques.append(critique)

            logger.info(f"Critic iteration {i+1}: score={critique.score:.2f}")

            if critique.is_acceptable:
                break

            # Improve based on critique
            current_response = await critic.improve(
                query, current_response, critique, context
            )
            improved = True

        return ReflectionResult(
            original_response=response,
            final_response=current_response,
            critiques=critiques,
            iterations=len(critiques),
            improved=improved,
            strategy=ReflectionStrategy.CRITIC,
        )

    async def reflect_iterative(
        self,
        query: str,
        response: str,
        context: Optional[Dict] = None,
    ) -> ReflectionResult:
        """Execute iterative refinement with both self and critic."""
        critiques = []
        current_response = response
        improved = False

        for i in range(self.max_iterations):
            # Alternate between self and critic
            if i % 2 == 0:
                reflector = self.self_reflector
                strategy_name = "self"
            else:
                reflector = self.critic_agent
                strategy_name = "critic"

            critique = await reflector.critique(query, current_response, context)
            critiques.append(critique)

            logger.info(
                f"Iterative {strategy_name} iteration {i+1}: score={critique.score:.2f}"
            )

            if critique.is_acceptable:
                break

            current_response = await reflector.improve(
                query, current_response, critique, context
            )
            improved = True

        return ReflectionResult(
            original_response=response,
            final_response=current_response,
            critiques=critiques,
            iterations=len(critiques),
            improved=improved,
            strategy=ReflectionStrategy.ITERATIVE,
        )

    async def reflect(
        self,
        query: str,
        response: str,
        strategy: ReflectionStrategy = ReflectionStrategy.SELF,
        context: Optional[Dict] = None,
        **kwargs,
    ) -> ReflectionResult:
        """Execute reflection with specified strategy.

        Args:
            query: Original query
            response: Response to reflect on
            strategy: Reflection strategy
            context: Additional context
            **kwargs: Strategy-specific arguments

        Returns:
            ReflectionResult
        """
        if strategy == ReflectionStrategy.SELF:
            return await self.reflect_self(query, response, context)
        elif strategy == ReflectionStrategy.CRITIC:
            domain = kwargs.get("domain", "general")
            return await self.reflect_critic(query, response, context, domain)
        elif strategy == ReflectionStrategy.ITERATIVE:
            return await self.reflect_iterative(query, response, context)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")


# Specialized critics for different domains
class CodeCritic(CriticAgent):
    """Specialized critic for code review."""

    CRITIC_SYSTEM_PROMPT = """You are a Code Review Expert. Analyze code responses for:
1. Correctness - Does the code work as intended?
2. Best Practices - Does it follow coding standards?
3. Security - Are there any vulnerabilities?
4. Performance - Is it efficient?
5. Readability - Is the code clean and documented?

Be thorough but constructive."""

    def __init__(self, llm: Any = None, strictness: float = 0.85) -> None:
        super().__init__(llm, domain="code", strictness=strictness)
        self.system_prompt = self.CRITIC_SYSTEM_PROMPT


class EducationCritic(CriticAgent):
    """Specialized critic for educational content."""

    CRITIC_SYSTEM_PROMPT = """You are an Education Content Reviewer. Analyze responses for:
1. Accuracy - Is the information factually correct?
2. Clarity - Is it explained clearly for the target audience?
3. Pedagogy - Does it use good teaching techniques?
4. Engagement - Is it interesting and motivating?
5. Completeness - Does it cover the topic adequately?

Focus on learning outcomes."""

    def __init__(self, llm: Any = None, strictness: float = 0.8) -> None:
        super().__init__(llm, domain="education", strictness=strictness)
        self.system_prompt = self.CRITIC_SYSTEM_PROMPT


class WritingCritic(CriticAgent):
    """Specialized critic for writing quality."""

    CRITIC_SYSTEM_PROMPT = """You are a Writing Quality Reviewer. Analyze responses for:
1. Grammar - Is the grammar correct?
2. Style - Is the writing style appropriate?
3. Structure - Is it well-organized?
4. Tone - Is the tone suitable?
5. Conciseness - Is it clear without being verbose?

Focus on communication effectiveness."""

    def __init__(self, llm: Any = None, strictness: float = 0.8) -> None:
        super().__init__(llm, domain="writing", strictness=strictness)
        self.system_prompt = self.CRITIC_SYSTEM_PROMPT
