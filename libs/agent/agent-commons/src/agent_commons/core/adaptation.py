"""Adaptation Client for Learning & Adaptation Service integration.

Provides a client to call the Learning & Adaptation Service /adapt endpoint
to get personalized prompt adaptations before sending to LLM.
"""

import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import aiohttp

logger = logging.getLogger(__name__)


@dataclass
class AdaptationResult:
    """Result from adaptation service."""

    original_prompt: str
    adapted_prompt: str
    applied_adaptations: List[str]
    context_enrichments: Dict[str, Any]
    system_instructions: List[str]

    @classmethod
    def from_dict(cls, data: dict) -> "AdaptationResult":
        """Create from API response."""
        result = data.get("result", {})
        return cls(
            original_prompt=result.get("original_prompt", ""),
            adapted_prompt=result.get("adapted_prompt", ""),
            applied_adaptations=result.get("applied_adaptations", []),
            context_enrichments=result.get("context_enrichments", {}),
            system_instructions=result.get("system_instructions", []),
        )


class AdaptationClient:
    """Client for Learning & Adaptation Service.

    Calls the /adapt endpoint to get personalized prompt adaptations
    based on user feedback and learned patterns.

    Example:
        client = AdaptationClient("http://learning-adaptation:8020")

        result = await client.adapt(
            prompt="Help me with math",
            user_id="user123",
            agent_id="tutor-agent",
        )

        if result:
            adapted_prompt = result.adapted_prompt
    """

    def __init__(
        self,
        service_url: str,
        timeout: float = 5.0,
        enabled: bool = True,
    ):
        """Initialize adaptation client.

        Args:
            service_url: Base URL of Learning & Adaptation Service
            timeout: Request timeout in seconds
            enabled: Whether adaptation is enabled
        """
        self.service_url = service_url.rstrip("/")
        self.timeout = timeout
        self.enabled = enabled
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            )
        return self._session

    async def close(self):
        """Close the client session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def adapt(
        self,
        prompt: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[AdaptationResult]:
        """Get adaptations for a prompt.

        Args:
            prompt: The prompt to adapt
            user_id: User identifier for personalization
            agent_id: Agent identifier
            session_id: Session identifier
            context: Additional context

        Returns:
            AdaptationResult if successful, None if failed or disabled
        """
        if not self.enabled:
            logger.debug("Adaptation disabled, skipping")
            return None

        try:
            session = await self._get_session()

            payload = {
                "prompt": prompt,
                "user_id": user_id,
                "agent_id": agent_id,
                "session_id": session_id,
                "context": context or {},
            }

            url = f"{self.service_url}/adapt"

            async with session.post(url, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    result = AdaptationResult.from_dict(data)

                    if result.applied_adaptations:
                        logger.info(
                            f"Applied {len(result.applied_adaptations)} adaptations: "
                            f"{result.applied_adaptations}"
                        )

                    return result
                elif response.status == 503:
                    # Service not ready
                    logger.debug("Adaptation service not ready")
                    return None
                else:
                    logger.warning(
                        f"Adaptation request failed: {response.status}"
                    )
                    return None

        except aiohttp.ClientError as e:
            # Connection error - service might be down
            logger.debug(f"Adaptation service unavailable: {e}")
            return None
        except Exception as e:
            logger.error(f"Adaptation error: {e}", exc_info=True)
            return None

    async def submit_feedback(
        self,
        session_id: str,
        conversation_id: str,
        message_id: str,
        feedback_type: str,
        is_positive: Optional[bool] = None,
        rating: Optional[float] = None,
        correction: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Submit feedback to adaptation service.

        Args:
            session_id: Session identifier
            conversation_id: Conversation identifier
            message_id: Message being rated
            feedback_type: Type of feedback (thumbs_up, thumbs_down, rating, correction)
            is_positive: Whether feedback is positive
            rating: Rating value (0-5)
            correction: User's correction text
            user_id: User identifier
            metadata: Additional metadata

        Returns:
            Feedback ID if successful, None if failed
        """
        if not self.enabled:
            return None

        try:
            session = await self._get_session()

            payload = {
                "session_id": session_id,
                "conversation_id": conversation_id,
                "message_id": message_id,
                "feedback_type": feedback_type,
                "is_positive": is_positive,
                "rating": rating,
                "correction": correction,
                "user_id": user_id,
                "metadata": metadata or {},
            }

            url = f"{self.service_url}/feedback"

            async with session.post(url, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("feedback_id")
                else:
                    logger.warning(f"Feedback submission failed: {response.status}")
                    return None

        except Exception as e:
            logger.debug(f"Feedback submission error: {e}")
            return None

    async def health_check(self) -> bool:
        """Check if adaptation service is healthy.

        Returns:
            True if service is healthy
        """
        try:
            session = await self._get_session()
            url = f"{self.service_url}/health"

            async with session.get(url) as response:
                return response.status == 200

        except Exception:
            return False


# Global client instance
_adaptation_client: Optional[AdaptationClient] = None


def get_adaptation_client(
    service_url: str = None,
    timeout: float = 5.0,
    enabled: bool = True,
) -> AdaptationClient:
    """Get or create global adaptation client.

    Args:
        service_url: Base URL of service (required on first call)
        timeout: Request timeout
        enabled: Whether adaptation is enabled

    Returns:
        AdaptationClient instance
    """
    global _adaptation_client

    if _adaptation_client is None:
        if service_url is None:
            # Default URL
            service_url = "http://learning-adaptation:8020"
        _adaptation_client = AdaptationClient(
            service_url=service_url,
            timeout=timeout,
            enabled=enabled,
        )

    return _adaptation_client


def reset_adaptation_client():
    """Reset global adaptation client (for testing)."""
    global _adaptation_client
    _adaptation_client = None
