"""Scenario detection for SD agent."""

import re
from typing import Tuple


def detect_scenario_type(query: str) -> str:
    """Detect the type of scenario from query.

    Args:
        query: User query

    Returns:
        Scenario type: question, scenario, roleplay
    """
    query_lower = query.lower()

    # Roleplay indicators
    roleplay_keywords = [
        "giả sử", "hãy giả vờ", "làm như", "nếu bạn là",
        "đóng vai", "tưởng tượng", "pretend", "roleplay"
    ]
    if any(kw in query_lower for kw in roleplay_keywords):
        return "roleplay"

    # Scenario indicators
    scenario_keywords = [
        "tình huống", "trường hợp", "nếu", "khi nào",
        "làm gì khi", "xử lý như thế nào", "scenario", "what if"
    ]
    if any(kw in query_lower for kw in scenario_keywords):
        return "scenario"

    # Default to question
    return "question"


def detect_topic_category(query: str) -> str:
    """Detect topic category from query.

    Args:
        query: User query

    Returns:
        Topic category: safety, social, emotional, or empty string
    """
    query_lower = query.lower()

    # Safety keywords
    safety_keywords = [
        "an toàn", "nguy hiểm", "tai nạn", "giao thông", "internet",
        "xâm hại", "bắt nạt", "bạo lực", "khẩn cấp", "cứu", "giúp đỡ",
        "safety", "danger", "emergency", "abuse", "bullying"
    ]
    if any(kw in query_lower for kw in safety_keywords):
        return "safety"

    # Social keywords
    social_keywords = [
        "bạn bè", "kết bạn", "giao tiếp", "làm việc nhóm", "hợp tác",
        "xung đột", "tranh cãi", "chia sẻ", "lắng nghe", "tôn trọng",
        "friends", "communication", "teamwork", "conflict", "social"
    ]
    if any(kw in query_lower for kw in social_keywords):
        return "social"

    # Emotional keywords
    emotional_keywords = [
        "cảm xúc", "buồn", "vui", "giận", "sợ", "lo lắng", "stress",
        "tự tin", "xấu hổ", "tự trọng", "đồng cảm", "thất vọng",
        "emotional", "feelings", "sad", "happy", "angry", "anxious"
    ]
    if any(kw in query_lower for kw in emotional_keywords):
        return "emotional"

    # No clear category detected
    return ""


def detect_sensitivity_level(query: str, topic_category: str) -> str:
    """Detect sensitivity level of the query.

    Args:
        query: User query
        topic_category: Detected topic category

    Returns:
        Sensitivity level: low, medium, high
    """
    query_lower = query.lower()

    # High sensitivity keywords
    high_sensitivity_keywords = [
        "xâm hại", "bạo lực", "tự tử", "tự làm đau", "ma túy",
        "rượu", "hút thuốc", "trầm cảm", "abuse", "violence",
        "suicide", "self-harm", "depression", "assault"
    ]
    if any(kw in query_lower for kw in high_sensitivity_keywords):
        return "high"

    # Medium sensitivity keywords
    medium_sensitivity_keywords = [
        "bắt nạt", "cô đơn", "sợ hãi", "lo lắng", "stress",
        "áp lực", "thất bại", "bị chê", "bullying", "lonely",
        "afraid", "anxious", "pressure", "failure"
    ]
    if any(kw in query_lower for kw in medium_sensitivity_keywords):
        return "medium"

    # Safety topics default to medium
    if topic_category == "safety":
        return "medium"

    # Emotional topics default to medium
    if topic_category == "emotional":
        return "medium"

    # Default to low
    return "low"


def analyze_query(query: str) -> Tuple[str, str, str]:
    """Analyze query to detect scenario type, topic, and sensitivity.

    Args:
        query: User query

    Returns:
        Tuple of (scenario_type, topic_category, sensitivity_level)
    """
    scenario_type = detect_scenario_type(query)
    topic_category = detect_topic_category(query)
    sensitivity_level = detect_sensitivity_level(query, topic_category)

    return scenario_type, topic_category, sensitivity_level
