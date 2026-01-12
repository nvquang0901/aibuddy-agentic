"""
Token Manager
Handles token counting and truncation for prompts
"""
import re
from typing import Optional, List, Tuple
import structlog

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

from .composed_prompt import ComposedPrompt, TokenBudget

logger = structlog.get_logger(__name__)


class TokenManager:
    """
    Manages token counting and truncation for LLM prompts

    Features:
    - Accurate token counting using tiktoken
    - Priority-based truncation
    - Budget allocation management
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        """
        Initialize TokenManager

        Args:
            model: Model name for tokenizer selection
        """
        self.model = model

        if TIKTOKEN_AVAILABLE:
            try:
                # Try to get encoding for specific model
                self.encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                # Fall back to cl100k_base (used by gpt-4o, gpt-4o-mini)
                self.encoding = tiktoken.get_encoding("cl100k_base")
            logger.info("tiktoken_initialized", model=model)
        else:
            self.encoding = None
            logger.warning("tiktoken_not_available", message="Using fallback token estimation")

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text

        Args:
            text: Text to count tokens for

        Returns:
            Token count
        """
        if not text:
            return 0

        if self.encoding:
            return len(self.encoding.encode(text))
        else:
            # Fallback: rough estimation (1 token ~= 4 chars for English, 2 for Vietnamese)
            return self._estimate_tokens(text)

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count without tiktoken

        Uses heuristics based on character count and language detection
        """
        if not text:
            return 0

        # Check if text contains significant Vietnamese
        vietnamese_pattern = r'[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]'
        vietnamese_chars = len(re.findall(vietnamese_pattern, text.lower()))
        total_chars = len(text)

        if total_chars > 0 and vietnamese_chars / total_chars > 0.1:
            # Vietnamese text: ~2 chars per token
            return int(total_chars / 2)
        else:
            # English/code: ~4 chars per token
            return int(total_chars / 4)

    def truncate_to_fit(
        self,
        prompt: ComposedPrompt,
        max_tokens: int,
        priorities: List[str] = None
    ) -> ComposedPrompt:
        """
        Truncate prompt to fit within token limit

        Args:
            prompt: ComposedPrompt to truncate
            max_tokens: Maximum allowed tokens
            priorities: Layer names in order of priority (lowest first to truncate)

        Returns:
            Truncated ComposedPrompt
        """
        if prompt.token_count <= max_tokens:
            return prompt

        # Default priorities: history first, then search_results
        if priorities is None:
            priorities = ["history", "search_results", "task", "grade", "subject", "base"]

        logger.info(
            "truncating_prompt",
            current_tokens=prompt.token_count,
            max_tokens=max_tokens
        )

        # Work with mutable copies
        current_content = prompt.content
        current_tokens = prompt.token_count
        truncated_layers = []

        for layer_name in priorities:
            if current_tokens <= max_tokens:
                break

            layer = prompt.get_layer(layer_name)
            if layer is None:
                continue

            # Calculate how much to truncate
            tokens_to_remove = current_tokens - max_tokens
            layer_tokens = layer.token_count

            if layer_tokens <= tokens_to_remove:
                # Remove entire layer content
                current_content = current_content.replace(layer.content, "")
                current_tokens -= layer_tokens
                truncated_layers.append(layer_name)
                logger.info(
                    "layer_removed",
                    layer=layer_name,
                    tokens_removed=layer_tokens
                )
            else:
                # Partial truncation
                truncated_content = self._truncate_content(
                    layer.content,
                    layer_tokens - tokens_to_remove
                )
                current_content = current_content.replace(
                    layer.content,
                    truncated_content
                )
                current_tokens = self.count_tokens(current_content)
                truncated_layers.append(f"{layer_name} (partial)")
                logger.info(
                    "layer_truncated",
                    layer=layer_name,
                    original_tokens=layer_tokens,
                    new_tokens=self.count_tokens(truncated_content)
                )

        # Create new ComposedPrompt
        return ComposedPrompt(
            content=current_content,
            token_count=self.count_tokens(current_content),
            layers=prompt.layers,  # Keep original layer info
            variables_used=prompt.variables_used,
            metadata={
                **prompt.metadata,
                "truncated": True,
                "truncated_layers": truncated_layers,
                "original_token_count": prompt.token_count
            }
        )

    def _truncate_content(self, content: str, target_tokens: int) -> str:
        """
        Truncate content to approximately target tokens

        Args:
            content: Content to truncate
            target_tokens: Target token count

        Returns:
            Truncated content
        """
        if self.encoding:
            tokens = self.encoding.encode(content)
            truncated_tokens = tokens[:target_tokens]
            return self.encoding.decode(truncated_tokens) + "..."
        else:
            # Fallback: estimate by characters
            char_per_token = len(content) / max(1, self.count_tokens(content))
            target_chars = int(target_tokens * char_per_token)
            return content[:target_chars] + "..."

    def check_budget(
        self,
        prompt: ComposedPrompt,
        budget: TokenBudget = None
    ) -> Tuple[bool, dict]:
        """
        Check if prompt fits within token budget

        Args:
            prompt: ComposedPrompt to check
            budget: TokenBudget to check against

        Returns:
            Tuple of (fits, details)
        """
        budget = budget or TokenBudget()
        breakdown = prompt.get_token_breakdown()

        details = {
            "total_tokens": prompt.token_count,
            "budget_total": budget.prompt_total,
            "fits": prompt.token_count <= budget.prompt_total,
            "utilization": prompt.token_count / budget.prompt_total if budget.prompt_total > 0 else 0,
            "breakdown": breakdown
        }

        # Check individual components if labeled
        warnings = []
        if "system" in breakdown and breakdown["system"] > budget.system:
            warnings.append(f"System exceeds budget: {breakdown['system']}/{budget.system}")
        if "search_results" in breakdown and breakdown["search_results"] > budget.search_results:
            warnings.append(f"Search results exceeds budget: {breakdown['search_results']}/{budget.search_results}")
        if "history" in breakdown and breakdown["history"] > budget.history:
            warnings.append(f"History exceeds budget: {breakdown['history']}/{budget.history}")

        details["warnings"] = warnings

        # Warning if over 80% utilization
        if details["utilization"] > 0.8:
            logger.warning(
                "high_token_utilization",
                utilization=f"{details['utilization']:.1%}",
                total=prompt.token_count,
                limit=budget.prompt_total
            )

        return details["fits"], details

    def split_for_streaming(
        self,
        text: str,
        chunk_size: int = 100
    ) -> List[str]:
        """
        Split text into chunks for streaming

        Args:
            text: Text to split
            chunk_size: Approximate tokens per chunk

        Returns:
            List of text chunks
        """
        if self.encoding:
            tokens = self.encoding.encode(text)
            chunks = []

            for i in range(0, len(tokens), chunk_size):
                chunk_tokens = tokens[i:i + chunk_size]
                chunks.append(self.encoding.decode(chunk_tokens))

            return chunks
        else:
            # Fallback: split by sentences/paragraphs
            sentences = re.split(r'(?<=[.!?])\s+', text)
            return sentences


# Global instance
_token_manager: Optional[TokenManager] = None


def get_token_manager(model: str = "gpt-4o-mini") -> TokenManager:
    """Get or create global TokenManager instance"""
    global _token_manager

    if _token_manager is None or _token_manager.model != model:
        _token_manager = TokenManager(model)

    return _token_manager


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Convenience function to count tokens"""
    return get_token_manager(model).count_tokens(text)
