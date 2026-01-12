"""
Fuzzy Matching Utilities
Functions for calculating match scores using various fuzzy matching algorithms
Ported from original chatUtil.py
"""
import re
from typing import Any, Dict

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

from .text_utils import normalize_for_fuzzy, normalize_for_regex


def get_match_score(query: str, interaction: Dict[str, Any]) -> float:
    """
    Calculates a match score for a given query against a single interaction
    by applying the correct matching strategy (regex or prioritized fuzzy).

    Args:
        query: User query to match
        interaction: Interaction dict containing user_prompt, type, meta_type

    Returns:
        Match score (0.0 to 100.0)
    """
    if not RAPIDFUZZ_AVAILABLE:
        # Fallback to simple comparison
        return 100.0 if query.lower().strip() == interaction.get("user_prompt", "").lower().strip() else 0.0

    user_prompt = interaction.get("user_prompt", "")

    clean_prompt = user_prompt
    # The meta_type is now more specific, so we can check for it here.
    if interaction.get("meta_type") in ["instruction", "placeholder_instruction"]:
        instr_prefix = "khi người dùng hỏi:"
        if user_prompt.lower().strip().startswith(instr_prefix.lower()):
            clean_prompt = user_prompt.strip()[len(instr_prefix):].strip()

    # Match using regex if it's ANY kind of placeholder.
    if interaction.get("meta_type") in ["placeholder", "placeholder_instruction"]:
        query_norm = normalize_for_regex(query)
        prompt_norm = normalize_for_regex(clean_prompt)

        parts = prompt_norm.split("[x]")
        escaped_parts = [re.escape(part) for part in parts]
        regex_pattern = "(.+?)".join(escaped_parts)
        regex_pattern = f"^{regex_pattern}$"

        return 95.0 if re.match(regex_pattern, query_norm) else 0.0
    else:
        query_norm = normalize_for_fuzzy(query)
        prompt_norm = normalize_for_fuzzy(clean_prompt)

        current_type = str(interaction.get("type"))

        # Ensure types 5 and 6 are treated with the highest strictness
        if current_type in ["1", "4", "5"]:
            return fuzz.ratio(query_norm, prompt_norm)
        elif current_type == "3":
            return fuzz.token_sort_ratio(query_norm, prompt_norm)
        elif current_type == "3_flexible":
            if not prompt_norm or not query_norm:
                return 0.0
            return fuzz.partial_ratio(prompt_norm, query_norm, score_cutoff=90)
        else:  # Covers Type "2"
            return fuzz.token_set_ratio(query_norm, prompt_norm)


def calculate_similarity(text1: str, text2: str, method: str = "ratio") -> float:
    """
    Calculate similarity between two texts using specified method.

    Args:
        text1: First text
        text2: Second text
        method: Similarity method - 'ratio', 'token_sort', 'token_set', 'partial'

    Returns:
        Similarity score (0.0 to 100.0)
    """
    if not RAPIDFUZZ_AVAILABLE:
        return 100.0 if text1.lower().strip() == text2.lower().strip() else 0.0

    norm1 = normalize_for_fuzzy(text1)
    norm2 = normalize_for_fuzzy(text2)

    if method == "ratio":
        return fuzz.ratio(norm1, norm2)
    elif method == "token_sort":
        return fuzz.token_sort_ratio(norm1, norm2)
    elif method == "token_set":
        return fuzz.token_set_ratio(norm1, norm2)
    elif method == "partial":
        return fuzz.partial_ratio(norm1, norm2)
    else:
        return fuzz.ratio(norm1, norm2)


__all__ = [
    "get_match_score",
    "calculate_similarity",
    "RAPIDFUZZ_AVAILABLE",
]
