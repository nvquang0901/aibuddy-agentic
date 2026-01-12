"""Message router for agent selection."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        return text

from orchestrator.routing.patterns import (
    MUSIC_PATTERN,
    SCORM_PATTERN,
    BOOK_PATTERNS,
    QUIZ_ANSWER_PATTERN,
    SUMMARY_KEYWORDS,
    THEORY_KEYWORDS,
    PRACTICE_KEYWORDS,
    QUIZ_CREATION_KEYWORDS,
)
from orchestrator.routing.keywords import ROUTING_KEYWORDS, score_by_keywords
from orchestrator.parsers import CommandParser
from orchestrator.classifiers import QueryClassifier, IntentClassifier
from orchestrator.agents.protocols import IAgentManager

logger = logging.getLogger(__name__)


@dataclass
class RoutingContext:
    """Context for routing decisions."""
    healthy_agents: Set[str] = field(default_factory=set)
    default_agent: str = "tutor"
    default_class: int = 12


class Router:
    """Handles message routing logic.

    Processing order follows aibuddy-ai chat.py:
    1. Image -> tutor (vision)
    2. Slash Command -> command_handler
    3. Music regex -> tutor (music)
    4. SCORM regex -> tutor (scorm)
    5. Short Query -> return clarification
    6. Book detection -> set subject
    7. Summary check -> summary agent
    8. Theory/Practice -> tutor/interactive_lesson
    9. Quiz pattern -> tutor (quiz)
    10. Subject keywords -> subject agent
    11. Default -> tutor
    """

    # Re-export patterns for backward compatibility
    ROUTING_KEYWORDS = ROUTING_KEYWORDS
    MUSIC_PATTERN = MUSIC_PATTERN
    SCORM_PATTERN = SCORM_PATTERN
    BOOK_PATTERNS = BOOK_PATTERNS
    QUIZ_ANSWER_PATTERN = QUIZ_ANSWER_PATTERN
    SUMMARY_KEYWORDS = SUMMARY_KEYWORDS
    THEORY_KEYWORDS = THEORY_KEYWORDS
    PRACTICE_KEYWORDS = PRACTICE_KEYWORDS
    QUIZ_CREATION_KEYWORDS = QUIZ_CREATION_KEYWORDS

    def __init__(
        self,
        agent_manager: IAgentManager,
        command_parser: Optional[CommandParser] = None,
        query_classifier: Optional[QueryClassifier] = None,
        intent_classifier: Optional[IntentClassifier] = None,
        default_agent: str = "tutor",
        llm: Any = None,
    ):
        """Initialize router.

        Args:
            agent_manager: Agent manager for health checks
            command_parser: Command parser instance
            query_classifier: Query classifier instance
            intent_classifier: Intent classifier instance
            default_agent: Default agent name
            llm: LLM for intelligent routing (optional)
        """
        self._agent_manager = agent_manager
        self._command_parser = command_parser or CommandParser()
        self._query_classifier = query_classifier or QueryClassifier()
        self._intent_classifier = intent_classifier or IntentClassifier()
        self._default_agent = default_agent
        self._llm = llm

    async def route(
        self,
        message: str,
        context: Optional[Dict] = None,
        has_images: bool = False,
        history: Optional[List[Dict]] = None,
    ) -> Tuple[str, float, Optional[Dict[str, Any]]]:
        """Route message to best agent.

        Args:
            message: User message
            context: Additional context
            has_images: Whether message includes images
            history: Conversation history (used to skip exit intent at start)

        Returns:
            Tuple of (agent_name, confidence, extracted_params)
        """
        # DEBUG: Log routing start
        logger.debug(
            "[DEBUG] ========== ROUTER START ==========",
            message_preview=message[:100] if message else "",
            message_length=len(message) if message else 0,
            has_images=has_images,
            context_keys=list(context.keys()) if context else [],
        )

        extracted_params: Dict[str, Any] = {}
        normalized_msg = unidecode(message.lower())
        logger.debug(f"[DEBUG] Normalized message: {normalized_msg[:100]}")

        # Get healthy agents for validation
        healthy_names = self._agent_manager.get_healthy_names()
        logger.debug(f"[DEBUG] Healthy agents: {healthy_names}")

        # Priority 1: Image
        if has_images:
            logger.info("Routing: Image detected -> tutor")
            logger.debug("[DEBUG] Routing decision: Priority 1 - Image")
            return "tutor", 1.0, {"intent": "image"}

        # Priority 2: Slash Command
        cmd_result = self._command_parser.parse(message)
        if cmd_result.is_command:
            logger.info(f"Routing: Command detected -> {cmd_result.command}")
            extracted_params["command"] = cmd_result.command
            extracted_params["args"] = cmd_result.args
            return "command_handler", 1.0, extracted_params

        # Priority 3: Music regex
        if MUSIC_PATTERN.search(message):
            logger.info("Routing: Music pattern -> tutor")
            return "tutor", 1.0, {"intent": "music"}

        # Priority 3.5: Exit/Stop intent (early detection before SCORM/content)
        # Only check exit intent if there's existing conversation (not at start)
        intent_result = self._intent_classifier.classify(message, has_images=has_images)
        if intent_result.intent == "exit" and history and len(history) > 0:
            logger.info("Routing: Exit intent detected -> returning exit response")
            return "tutor", 1.0, {"intent": "exit"}

        # Priority 4: SCORM regex
        scorm_match = SCORM_PATTERN.search(message)
        if scorm_match:
            groups = scorm_match.groups()
            class_num, lesson_num = self._extract_scorm_params(groups)
            logger.info(
                f"Routing: SCORM pattern -> tutor (class={class_num}, lesson={lesson_num})"
            )
            return "tutor", 1.0, {
                "intent": "scorm",
                "class_num": class_num,
                "lesson_num": lesson_num,
            }

        # Priority 5: Short Query clarification
        default_class = context.get("class_num", 12) if context else 12
        query_result = self._query_classifier.classify(message, class_name=default_class)

        if query_result.lesson_num:
            extracted_params["lesson_num"] = query_result.lesson_num
        if query_result.class_num:
            extracted_params["class_num"] = query_result.class_num

        # Return clarification only if no specific intent keywords
        if query_result.needs_clarification:
            has_intent = (
                self._is_summary_request(normalized_msg) or
                self._is_theory_request(normalized_msg) or
                self._is_practice_request(normalized_msg) or
                self._is_quiz_creation(normalized_msg)
            )
            if not has_intent:
                logger.info("Routing: Short query needs clarification")
                return "clarification", 1.0, {
                    "needs_clarification": True,
                    "clarification_prompt": query_result.clarification_prompt,
                    "lesson_num": query_result.lesson_num,
                    "class_num": query_result.class_num,
                }

        # Priority 6: Book detection
        detected_book = self._detect_book(message)
        if detected_book:
            extracted_params["subject"] = detected_book

        # Priority 7: Summary check
        if self._is_summary_request(normalized_msg):
            logger.info("Routing: Summary request -> summary")
            extracted_params["intent"] = "summary"
            if "summary" in healthy_names:
                return "summary", 1.0, extracted_params
            return "tutor", 0.9, extracted_params

        # Priority 8: Theory/Practice
        if self._is_theory_request(normalized_msg):
            extracted_params["intent"] = "theory"
            if detected_book and detected_book in healthy_names:
                logger.info(f"Routing: Theory request + subject -> {detected_book}")
                return detected_book, 1.0, extracted_params
            logger.info("Routing: Theory request -> tutor")
            return "tutor", 1.0, extracted_params

        if self._is_practice_request(normalized_msg):
            extracted_params["intent"] = "practice"
            if detected_book and detected_book in healthy_names:
                logger.info(f"Routing: Practice request + subject -> {detected_book}")
                return detected_book, 1.0, extracted_params
            if "interactive_lesson" in healthy_names:
                logger.info("Routing: Practice request -> interactive_lesson")
                return "interactive_lesson", 1.0, extracted_params
            return "tutor", 0.9, extracted_params

        # Priority 9: Quiz patterns
        quiz_answers = self._extract_quiz_answers(message)
        if quiz_answers:
            logger.info("Routing: Quiz answers -> tutor")
            return "tutor", 0.95, {
                "intent": "quiz_evaluation",
                "answers": quiz_answers,
                **extracted_params,
            }

        if self._is_quiz_creation(normalized_msg):
            logger.info("Routing: Quiz creation -> tutor")
            extracted_params["intent"] = "quiz_creation"
            return "tutor", 0.9, extracted_params

        # Priority 10: Subject agent
        if detected_book and detected_book in healthy_names:
            logger.info(f"Routing: Subject detected -> {detected_book}")
            logger.debug(f"[DEBUG] Routing decision: Priority 10 - Subject detected: {detected_book}")
            return detected_book, 0.8, extracted_params

        # Priority 11: Keyword scoring fallback
        scores = score_by_keywords(message, healthy_names)
        logger.debug(f"[DEBUG] Keyword scores: {scores}")
        if scores:
            best = max(scores.items(), key=lambda x: x[1])
            if best[1] > 0:
                logger.info(f"Routing: Keyword match -> {best[0]}")
                logger.debug(f"[DEBUG] Routing decision: Priority 11 - Keyword match: {best[0]} (score: {best[1]})")
                return best[0], best[1], extracted_params

        # Default: tutor
        logger.info("Routing: Default -> tutor")
        logger.debug(
            "[DEBUG] Routing decision: Default fallback",
            default_agent=self._default_agent,
            detected_book=detected_book,
            extracted_params=extracted_params,
        )
        return self._default_agent, 0.5, extracted_params

    def _detect_book(self, message: str) -> Optional[str]:
        """Detect book/subject from message."""
        for book, pattern in BOOK_PATTERNS.items():
            if pattern.search(message):
                return book
        return None

    def _is_summary_request(self, normalized_msg: str) -> bool:
        """Check if summary request."""
        return any(kw in normalized_msg for kw in SUMMARY_KEYWORDS)

    def _is_theory_request(self, normalized_msg: str) -> bool:
        """Check if theory request."""
        return any(kw in normalized_msg for kw in THEORY_KEYWORDS)

    def _is_practice_request(self, normalized_msg: str) -> bool:
        """Check if practice request."""
        return any(kw in normalized_msg for kw in PRACTICE_KEYWORDS)

    def _is_quiz_creation(self, normalized_msg: str) -> bool:
        """Check if quiz creation request."""
        return any(kw in normalized_msg for kw in QUIZ_CREATION_KEYWORDS)

    def _extract_quiz_answers(self, message: str) -> List[Dict]:
        """Extract quiz answers from 1-A 2-B pattern."""
        matches = QUIZ_ANSWER_PATTERN.findall(message)
        if len(matches) >= 2:
            return [{"question_num": int(m[0]), "answer": m[1].upper()} for m in matches]
        return []

    def _extract_scorm_params(self, groups: tuple) -> Tuple[int, int]:
        """Extract class_num and lesson_num from SCORM regex groups.

        SCORM_PATTERN has 8 groups for different formats:
        - Groups 0,1: lop X bai Y (ASCII)
        - Groups 2,3: lớp X bài Y (Unicode)
        - Groups 4,5: bai Y lop X (ASCII, reversed)
        - Groups 6,7: bài Y lớp X (Unicode, reversed)
        """
        if groups[0] and groups[1]:
            return int(groups[0]), int(groups[1])
        if groups[2] and groups[3]:
            return int(groups[2]), int(groups[3])
        if groups[4] and groups[5]:
            return int(groups[5]), int(groups[4])
        if groups[6] and groups[7]:
            return int(groups[7]), int(groups[6])
        return 10, 1

    async def _llm_route(
        self,
        message: str,
        context: Optional[Dict] = None,
    ) -> str:
        """Use LLM for routing.

        Args:
            message: User message
            context: Additional context

        Returns:
            Agent name
        """
        if not self._llm:
            return self._default_agent

        agent_descriptions = []
        for agent in self._agent_manager.get_all_agents():
            desc = agent.metadata.get("description", "No description")
            caps = agent.metadata.get("capabilities", [])
            agent_descriptions.append(
                f"- {agent.name}: {desc} (capabilities: {', '.join(caps)})"
            )

        prompt = f"""Select the most appropriate agent for this message.

Message: {message}

Available agents:
{chr(10).join(agent_descriptions)}

Return ONLY the agent name."""

        response = await self._llm.generate([{"role": "user", "content": prompt}])
        return response.content.strip().lower()
