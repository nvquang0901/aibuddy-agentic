"""
Script Engine - Matching user input against expected prompts.
Handles different interaction types with fuzzy matching.
"""
import re
from typing import Optional, Dict, Any, Tuple

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        return text


class ScriptEngine:
    """Engine for matching user input against scripted interactions."""

    # Matching threshold for fuzzy matching (0-100)
    FUZZY_THRESHOLD = 80

    def normalize(self, text: str) -> str:
        """
        Normalize text for matching.

        Args:
            text: Input text

        Returns:
            Normalized lowercase text without diacritics
        """
        return unidecode(text.lower().strip())

    def match_type_1(
        self,
        user_input: str,
        expected_prompt: str
    ) -> bool:
        """
        Match Type 1 - Scripted Dialogue (exact/fuzzy match).

        Args:
            user_input: User's input
            expected_prompt: Expected prompt from script

        Returns:
            True if match
        """
        if not RAPIDFUZZ_AVAILABLE:
            # Fallback to simple contains check
            return self.normalize(expected_prompt) in self.normalize(user_input)

        normalized_input = self.normalize(user_input)
        normalized_expected = self.normalize(expected_prompt)

        score = fuzz.ratio(normalized_input, normalized_expected)
        return score >= self.FUZZY_THRESHOLD

    def match_type_2(
        self,
        user_input: str,
        expected_prompt: str,
        parameters: str
    ) -> Tuple[bool, Dict[str, str]]:
        """
        Match Type 2 - Instructional with parameter extraction.

        Args:
            user_input: User's input
            expected_prompt: Expected prompt with [x] placeholder
            parameters: Parameter description (e.g., "x là tên bất kỳ")

        Returns:
            Tuple of (match, extracted_params)
        """
        # Replace [x] with regex capture group
        pattern = re.sub(r'\[x\]', r'(.+)', expected_prompt, flags=re.IGNORECASE)
        pattern = re.escape(pattern).replace(r'\\ \\(', r'(').replace(r'\\)\\', r')')

        # Build flexible pattern
        normalized_input = user_input.strip()
        normalized_expected = expected_prompt.replace('[x]', '').strip()

        # Try regex match first
        try:
            regex_pattern = expected_prompt.replace('[x]', '(.+)')
            match = re.match(regex_pattern, normalized_input, re.IGNORECASE)
            if match:
                extracted = match.group(1).strip()
                return True, {"x": extracted}
        except Exception:
            pass

        # Fallback: fuzzy match without parameter
        if RAPIDFUZZ_AVAILABLE:
            base_expected = self.normalize(expected_prompt.replace('[x]', ''))
            base_input = self.normalize(user_input)

            # Check if base pattern matches
            score = fuzz.partial_ratio(base_expected, base_input)
            if score >= self.FUZZY_THRESHOLD:
                # Try to extract parameter
                # Find the part that doesn't match the expected pattern
                words = user_input.split()
                expected_words = expected_prompt.replace('[x]', '').split()
                expected_normalized = [self.normalize(w) for w in expected_words]

                remaining = []
                for word in words:
                    if self.normalize(word) not in expected_normalized:
                        remaining.append(word)

                if remaining:
                    return True, {"x": ' '.join(remaining)}
                return True, {"x": ""}

        return False, {}

    def match_interaction(
        self,
        user_input: str,
        interaction: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, str]]:
        """
        Match user input against an interaction.

        Args:
            user_input: User's input
            interaction: Interaction dict with type, user_prompt, etc.

        Returns:
            Tuple of (match, extracted_params)
        """
        interaction_type = interaction.get("type", "1")
        expected_prompt = interaction.get("user_prompt", "")
        parameters = interaction.get("parameters", "")

        if interaction_type == "1":
            # Scripted dialogue
            matched = self.match_type_1(user_input, expected_prompt)
            return matched, {}

        elif interaction_type == "2":
            # Instructional with parameters
            return self.match_type_2(user_input, expected_prompt, parameters)

        elif interaction_type in ["3", "4", "5", "6"]:
            # Media, Math, Multimodal, Extended - use fuzzy match
            matched = self.match_type_1(user_input, expected_prompt)
            return matched, {}

        return False, {}

    def get_response(
        self,
        interaction: Dict[str, Any],
        extracted_params: Dict[str, str]
    ) -> str:
        """
        Get AI response for an interaction, replacing parameters.

        Args:
            interaction: Interaction dict
            extracted_params: Extracted parameters

        Returns:
            AI response with replaced parameters
        """
        response = interaction.get("ai_response", "")

        # Replace parameters
        for key, value in extracted_params.items():
            response = response.replace(f"[{key}]", value)

        return response
