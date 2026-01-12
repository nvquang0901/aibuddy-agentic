"""Routing keywords for agent selection."""

from typing import Dict, List

# Keywords for routing to specific agents
ROUTING_KEYWORDS: Dict[str, List[str]] = {
    # Subject-specific agents
    "ttnt": [
        "trí tuệ nhân tạo", "tri tue nhan tao", "artificial intelligence",
        "machine learning", "deep learning", "neural network",
        "học máy", "mạng nơ-ron", "ttnt",
    ],
    "vhnt": [
        "văn hóa nghệ thuật", "van hoa nghe thuat", "văn hóa nghê thuật",
        "nghệ thuật", "nghe thuat", "văn hóa", "van hoa", "vhnt",
    ],
    "htlt": [
        "hành trình lý tưởng", "hanh trinh ly tuong", "lý tưởng", "ly tuong",
        "hành trình lí tưởng", "hanh trinh li tuong", "lí tưởng", "li tuong",
        "htlt", "ht l t",
    ],
    "sd": [
        "sống đẹp", "song dep", "gương bác hồ", "guong bac ho",
        "sống đẹp theo gương bác hồ", "song dep theo guong bac ho",
        "sdgbh", "s d g b h", "sách đọc", "sach doc",
        # Politics keywords for Bác Hồ content routing
        "bác hồ", "bac ho", "hồ chí minh", "ho chi minh",
        "chủ tịch hồ chí minh", "chu tich ho chi minh",
        "nguyễn tất thành", "nguyen tat thanh",
        "nguyễn ái quốc", "nguyen ai quoc",
    ],
    "block": [
        "block", "block studio", "lập trình khối", "lap trinh khoi",
        "lập trình trực quan", "lap trinh truc quan",
        "scratch", "blockly", "kéo thả", "keo tha", "visual programming",
    ],
    # Generic agents
    "tutor": [
        "học", "giải thích", "dạy", "bài", "kiến thức", "hiểu",
        "learn", "teach", "explain", "lesson", "understand",
        "ví dụ", "example", "tại sao", "why", "như thế nào", "how",
    ],
    "research": [
        "tìm", "search", "tra cứu", "research", "thông tin",
        "information", "find", "lookup", "data",
    ],
    "writer": [
        "viết", "write", "soạn", "compose", "draft",
        "báo cáo", "report", "văn bản", "document",
    ],
}


def score_by_keywords(message: str, available_agents: set) -> Dict[str, float]:
    """Score agents by keyword matching.

    Args:
        message: User message
        available_agents: Set of available agent names

    Returns:
        Dict mapping agent name to score (0.0 to 1.0)
    """
    message_lower = message.lower()
    scores = {}

    for agent_name, keywords in ROUTING_KEYWORDS.items():
        if agent_name not in available_agents:
            continue

        matches = sum(1 for kw in keywords if kw in message_lower)
        scores[agent_name] = min(matches * 0.2, 1.0)

    return scores
