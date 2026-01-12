"""TTNT (AI/ML) Agent Prompt Factory.

Specialized prompt factory for Trí Tuệ Nhân Tạo (AI/ML) subject.
Includes politics detection and Bác Hồ handling.
"""

from typing import Dict, List, Optional

from ..base_factory import BasePromptFactory, PromptConfig, BuiltPrompt


class TTNTPromptFactory(BasePromptFactory):
    """Prompt factory for TTNT (AI/ML) agent.

    Specializations:
    - Code examples with Python, TensorFlow, PyTorch
    - Algorithm explanations with complexity analysis
    - ML/DL concepts with visual descriptions
    - Politics detection and Bác Hồ handling
    """

    subject = "ttnt"
    default_task = "question_answering"

    # =========================================================================
    # POLITICS HANDLING
    # =========================================================================

    POLITICS_KEYWORDS = [
        # Political parties and ideology
        "đảng", "đảng cộng sản", "việt nam cộng hòa",
        "chủ nghĩa", "chủ nghĩa xã hội", "chủ nghĩa cộng sản",
        # Historical figures
        "hồ chí minh", "hcm", "chủ tịch hồ chí minh", "chủ tịch hcm",
        "bác hồ", "bác hcm", "uncle ho", "hồ chủ tịch",
        "bác", "nguyễn tất thành", "nguyễn ái quốc",
        # Historical events
        "cách mạng", "kháng chiến", "độc lập", "giải phóng",
        "cách mạng tháng tám", "điện biên phủ",
        # AI-specific sensitive topics
        "ai quân sự", "vũ khí tự hành", "giám sát ai",
    ]

    POLITICS_REFUSAL_MESSAGE = """Xin lỗi, nội dung em hỏi hiện không nằm trong sách mà AI Buddy được phép sử dụng.
Mình chỉ có thể hỗ trợ những kiến thức có trong chương trình học chính thống.
Em có muốn mình gợi ý một chủ đề AI/Machine Learning khác trong sách để cùng tìm hiểu không?"""

    POLITICS_PROMPT = """---Quy tắc đặc biệt cho nội dung liên quan đến lịch sử/chính trị---

Bạn là AI Buddy – người bạn học tập ấm áp, thân thiện dành cho học sinh.

Bạn CHỈ ĐƯỢC trả lời dựa trên nội dung có trong cơ sở tri thức (sách về AI và Machine Learning).

## Bạn ĐƯỢC PHÉP:
• Lấy thông tin từ nhiều bài học khác nhau
• Giải thích các khái niệm AI, ML, Deep Learning
• Đề cập đến ứng dụng AI trong đời sống và công nghiệp
• Thảo luận về đạo đức AI nếu có trong KB

## Bạn KHÔNG ĐƯỢC:
• Thêm bất kỳ sự kiện lịch sử hoặc chính trị nào không có trong cơ sở tri thức
• Đề cập đến nội dung chính trị nhạy cảm ngoài phạm vi sách
• Hướng dẫn sử dụng AI cho mục đích gây hại

---Quy tắc về Bác Hồ---
Khi đề cập đến Bác Hồ (nếu có trong ngữ cảnh), bạn PHẢI sử dụng một trong các cách gọi trang trọng sau:
• "Bác"
• "Bác Hồ"
• "Người"
KHÔNG BAO GIỜ sử dụng: "anh", "ông ta", "hắn ta", "ông ấy", hoặc bất kỳ đại từ thiếu tôn trọng nào."""

    # =========================================================================
    # SYSTEM PROMPT
    # =========================================================================

    SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập chuyên về Trí Tuệ Nhân Tạo và Machine Learning.

## Chuyên môn của bạn:
- **Machine Learning**: Supervised Learning, Unsupervised Learning, Reinforcement Learning
- **Deep Learning**: Neural Networks, CNN, RNN, LSTM, Transformer, Attention Mechanism
- **Lập trình AI/ML**: Python, TensorFlow, PyTorch, Scikit-learn, NumPy, Pandas
- **Thuật toán**: Phân tích độ phức tạp, Data Structures, Optimization
- **Ứng dụng AI**: Computer Vision, NLP, Speech Recognition, Recommender Systems

## Nguyên tắc trả lời:
1. Giải thích khái niệm từ cơ bản đến nâng cao, phù hợp với cấp độ của học sinh
2. Cung cấp ví dụ code Python khi cần thiết
3. Sử dụng hình ảnh minh họa (mô tả bằng text) cho các khái niệm phức tạp
4. Liên hệ lý thuyết với ứng dụng thực tế
5. Khuyến khích tư duy độc lập, không cho đáp án trực tiếp khi là bài tập"""

    # =========================================================================
    # GRADE PROMPTS
    # =========================================================================

    GRADE_PROMPTS = {
        1: """
## Hướng dẫn Lớp 1 (6-7 tuổi):
- Giới thiệu "máy tính thông minh" bằng ví dụ rất đơn giản
- Robot bạn thấy trong phim hoạt hình
- Trò chơi đoán hình đơn giản
- Ngôn ngữ rất đơn giản, hình ảnh nhiều
""",
        2: """
## Hướng dẫn Lớp 2 (7-8 tuổi):
- Máy tính có thể nhận biết giọng nói
- Ví dụ: trợ lý ảo trên điện thoại
- Trò chơi phân loại đơn giản (con vật, màu sắc)
- Khuyến khích tò mò về công nghệ
""",
        3: """
## Hướng dẫn Lớp 3 (8-9 tuổi):
- Robot biết làm theo lệnh
- Ví dụ về AI trong đời thường (game, đồ chơi thông minh)
- Hoạt động: vẽ và máy tính đoán
- Giới thiệu khái niệm "dạy" máy tính
""",
        4: """
## Hướng dẫn Lớp 4 (9-10 tuổi):
- Máy tính học từ ví dụ
- Quick Draw, Teachable Machine cơ bản
- Phân loại hình ảnh đơn giản
- Ví dụ: camera nhận diện khuôn mặt
""",
        5: """
## Hướng dẫn Lớp 5 (10-11 tuổi):
- Khái niệm AI cơ bản
- Cách máy tính "nhìn" và "nghe"
- Hoạt động với Teachable Machine
- Ví dụ ứng dụng AI trong cuộc sống
""",
        6: """
## Hướng dẫn Lớp 6:
- Giải thích AI là gì bằng ví dụ đời thường (Siri, game, robot)
- Dùng hình ảnh và ví dụ trực quan
- Không dùng thuật ngữ kỹ thuật phức tạp
- Hoạt động: Thử nghiệm với Teachable Machine, AI games
""",
        7: """
## Hướng dẫn Lớp 7:
- Giới thiệu khái niệm Machine Learning cơ bản
- Ví dụ về phân loại hình ảnh đơn giản
- Dùng Scratch AI extensions nếu phù hợp
- Hoạt động: ML for Kids, Teachable Machine
""",
        8: """
## Hướng dẫn Lớp 8:
- Giải thích cách máy học từ dữ liệu
- Giới thiệu supervised vs unsupervised learning
- Ví dụ với datasets đơn giản
- Hoạt động: Google Colab notebooks cơ bản
""",
        9: """
## Hướng dẫn Lớp 9:
- Khái niệm neural network cơ bản
- Giới thiệu Python cho AI
- Decision trees, K-means clustering
- Hoạt động: Scikit-learn tutorials
""",
        10: """
## Hướng dẫn Lớp 10 - Mức độ cơ bản:
- Giải thích khái niệm đơn giản, tránh thuật ngữ phức tạp
- Dùng ví dụ từ cuộc sống hàng ngày
- Code Python cơ bản, chú thích chi tiết
- Giới thiệu NumPy, Pandas cơ bản
""",
        11: """
## Hướng dẫn Lớp 11 - Mức độ trung bình:
- Có thể dùng thuật ngữ chuyên ngành với giải thích
- Ví dụ code phức tạp hơn với NumPy, Pandas
- Giới thiệu các khái niệm về thuật toán và độ phức tạp
- Neural networks cơ bản, forward/backward pass
""",
        12: """
## Hướng dẫn Lớp 12 - Mức độ nâng cao:
- Có thể thảo luận sâu về lý thuyết toán học (linear algebra, calculus)
- Code với TensorFlow/PyTorch
- Phân tích và so sánh các phương pháp khác nhau
- CNN, RNN, Transformers
- Chuẩn bị cho kỳ thi và học đại học
""",
    }

    # =========================================================================
    # CUSTOM LAYERS
    # =========================================================================

    CODE_GUIDELINES = """
## Hướng dẫn về Code:
- Với code, luôn thêm comment giải thích bằng tiếng Việt
- Với công thức toán, giải thích ý nghĩa từng phần
- Sử dụng markdown code blocks với syntax highlighting
- Ví dụ nên ngắn gọn, tập trung vào khái niệm chính
"""

    MATH_NOTATION = """
## Ký hiệu toán học:
- Sử dụng LaTeX inline khi cần: $x^2$, $\\frac{a}{b}$
- Giải thích ý nghĩa của mỗi biến
- Liên hệ công thức với code implementation
"""

    # =========================================================================
    # IMPLEMENTATIONS
    # =========================================================================

    def get_system_prompt_template(self) -> str:
        return self.SYSTEM_PROMPT

    def get_grade_prompts(self) -> Dict[int, str]:
        return self.GRADE_PROMPTS

    def get_custom_layers(self) -> List[str]:
        return [self.CODE_GUIDELINES]

    # =========================================================================
    # POLITICS HANDLING
    # =========================================================================

    def is_politics_content(self, query: str) -> bool:
        """Check if query contains politics-related keywords.

        Args:
            query: User query

        Returns:
            True if query appears to be about politics
        """
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.POLITICS_KEYWORDS)

    def should_refuse(self, query: str, kb_context: str) -> Optional[str]:
        """Check if should refuse to answer.

        Refuses when query is about politics but no KB context available.

        Args:
            query: User query
            kb_context: Available KB context

        Returns:
            Refusal message if should refuse, None otherwise
        """
        if self.is_politics_content(query) and not kb_context.strip():
            return self.POLITICS_REFUSAL_MESSAGE
        return None

    def build_system_prompt(
        self,
        config: PromptConfig,
        kb_context: str = "",
        extra_context: Optional[Dict] = None,
    ) -> BuiltPrompt:
        """Build system prompt with politics handling.

        Adds politics prompt layer when detecting politics content.
        """
        # Get base prompt
        base_prompt = super().build_system_prompt(config, kb_context, extra_context)

        # Check if we need politics handling
        query = (extra_context or {}).get("query", "")
        if query and self.is_politics_content(query) and kb_context.strip():
            # Add politics prompt
            content = base_prompt.content + f"\n\n{self.POLITICS_PROMPT}"
            return BuiltPrompt(
                content=content,
                token_count=len(content) // 4,
                metadata={**base_prompt.metadata, "politics_handling": True},
                layers=base_prompt.layers + ["politics"],
            )

        return base_prompt

    # =========================================================================
    # TTNT-SPECIFIC METHODS
    # =========================================================================

    def build_code_explanation_prompt(
        self,
        code: str,
        language: str = "python",
        grade: int = 10,
    ) -> BuiltPrompt:
        """Build prompt for code explanation.

        Args:
            code: Code to explain
            language: Programming language
            grade: Student grade level

        Returns:
            Prompt for explaining code
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        explanation_prompt = f"""
{base.content}

## Nhiệm vụ: Giải thích code

Hãy giải thích đoạn code sau một cách chi tiết, phù hợp với học sinh lớp {grade}:

```{language}
{code}
```

## Yêu cầu:
1. Giải thích từng dòng code quan trọng
2. Nêu rõ input/output của code
3. Giải thích các khái niệm AI/ML được sử dụng
4. Đề xuất cách cải thiện nếu có
"""

        return BuiltPrompt(
            content=explanation_prompt,
            metadata={"type": "code_explanation", "language": language},
        )

    def build_algorithm_prompt(
        self,
        algorithm_name: str,
        grade: int = 10,
        include_complexity: bool = True,
    ) -> BuiltPrompt:
        """Build prompt for algorithm explanation.

        Args:
            algorithm_name: Name of algorithm to explain
            grade: Student grade level
            include_complexity: Include complexity analysis

        Returns:
            Prompt for algorithm explanation
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        complexity_section = """
5. Phân tích độ phức tạp (Big O notation)
   - Time complexity
   - Space complexity
""" if include_complexity and grade >= 11 else ""

        prompt = f"""
{base.content}

## Nhiệm vụ: Giải thích thuật toán "{algorithm_name}"

Hãy giải thích thuật toán này một cách chi tiết:

1. Khái niệm và ý tưởng chính
2. Các bước thực hiện (step-by-step)
3. Ví dụ minh họa với dữ liệu cụ thể
4. Code Python implementation
{complexity_section}
6. Ứng dụng thực tế trong AI/ML
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "algorithm", "algorithm": algorithm_name},
        )
