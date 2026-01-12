"""Fallback response handler."""

from typing import Optional

from agent_commons.http.middleware import AgentLogger
from agent_tutor.agent.config import AgentLoopConfig
from agent_tutor.agent.state import AgentLoopState

logger = AgentLogger("agent_tutor.fallback")


class FallbackHandler:
    """Handle fallback responses when agent cannot complete."""

    def __init__(self, config: Optional[AgentLoopConfig] = None):
        """Initialize handler.

        Args:
            config: Agent configuration
        """
        self.config = config or AgentLoopConfig()

    def get_fallback_response(
        self,
        state: AgentLoopState,
        reason: str = "max_iterations",
        language: str = "en",
    ) -> str:
        """Get fallback response based on reason and language.

        Args:
            state: Current agent state
            reason: Reason for fallback
            language: Response language

        Returns:
            Fallback response string
        """
        if not self.config.enable_fallback:
            return ""

        # Select template based on language
        if language.lower() in ["vi", "vie", "vietnamese"]:
            template = self.config.fallback_template_vi
        else:
            template = self.config.fallback_template

        # Customize based on reason
        if reason == "max_iterations":
            prefix = self._get_max_iterations_prefix(state, language)
        elif reason == "tool_error":
            prefix = self._get_tool_error_prefix(state, language)
        elif reason == "llm_error":
            prefix = self._get_llm_error_prefix(language)
        else:
            prefix = ""

        response = f"{prefix}{template}" if prefix else template

        logger.info(f"Fallback response generated: {reason}")
        return response

    def _get_max_iterations_prefix(
        self,
        state: AgentLoopState,
        language: str,
    ) -> str:
        """Get prefix for max iterations fallback."""
        iterations = state.get("current_iteration", 0)

        if language.lower() in ["vi", "vie"]:
            return f"Sau {iterations} bước xử lý, "
        return f"After {iterations} processing steps, "

    def _get_tool_error_prefix(
        self,
        state: AgentLoopState,
        language: str,
    ) -> str:
        """Get prefix for tool error fallback."""
        # Get last error from observations
        observations = state.get("observations", [])
        last_error = ""
        if observations:
            last_obs = observations[-1]
            if isinstance(last_obs, dict):
                last_error = last_obs.get("error", "")

        if language.lower() in ["vi", "vie"]:
            return "Đã xảy ra lỗi khi xử lý công cụ. "
        return "An error occurred while processing. "

    def _get_llm_error_prefix(self, language: str) -> str:
        """Get prefix for LLM error fallback."""
        if language.lower() in ["vi", "vie"]:
            return "Đã xảy ra lỗi khi xử lý yêu cầu. "
        return "An error occurred while processing your request. "

    def should_fallback(self, state: AgentLoopState) -> bool:
        """Check if fallback is needed.

        Args:
            state: Current agent state

        Returns:
            True if fallback needed
        """
        # Check max iterations
        current = state.get("current_iteration", 0)
        max_iter = state.get("max_iterations", 10)
        if current >= max_iter:
            return True

        # Check for error state
        if state.get("error"):
            return True

        return False

    def create_partial_response(
        self,
        state: AgentLoopState,
        language: str = "en",
    ) -> str:
        """Create response from partial progress.

        Args:
            state: Current agent state
            language: Response language

        Returns:
            Partial response with available information
        """
        thoughts = state.get("thoughts", [])
        observations = state.get("observations", [])

        # Collect useful observations
        useful_info = []
        for obs in observations:
            if isinstance(obs, dict) and obs.get("result") and not obs.get("error"):
                result = obs.get("result", "")
                if isinstance(result, str) and len(result) > 10:
                    useful_info.append(result)

        if useful_info:
            if language.lower() in ["vi", "vie"]:
                prefix = "Dựa trên thông tin tôi tìm được:\n\n"
            else:
                prefix = "Based on the information I found:\n\n"

            return prefix + "\n\n".join(useful_info[:3])

        return self.get_fallback_response(state, "max_iterations", language)
