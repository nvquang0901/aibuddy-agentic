"""HTLT (Hành trình lí tưởng - Tuổi trẻ Việt Nam) Agent Prompt Factory.

Specialized prompt factory for Hành trình lí tưởng - Tuổi trẻ Việt Nam subject.
Includes politics detection and Bác Hồ handling.
"""

from typing import Dict, List, Optional

from ..base_factory import BasePromptFactory, PromptConfig, BuiltPrompt


class HTLTPromptFactory(BasePromptFactory):
    """Prompt factory for HTLT (Hành trình lí tưởng - Tuổi trẻ Việt Nam) agent.

    Specializations:
    - Lý tưởng thanh niên Việt Nam
    - Gương thanh niên tiêu biểu, Đoàn viên ưu tú
    - Hoạt động Đoàn - Đội
    - Giá trị đạo đức, tinh thần xung kích
    - Kỹ năng sống và phục vụ cộng đồng
    - Politics detection and Bác Hồ handling
    """

    subject = "htlt"
    default_task = "question_answering"

    # KB-only mode: HTLT only uses Knowledge Base, no LLM generation
    kb_only_mode = True

    # =========================================================================
    # KB-ONLY MODE CONSTRAINT
    # =========================================================================

    KB_ONLY_PROMPT = """---QUY TẮC QUAN TRỌNG: CHỈ TRẢ LỜI TỪ CƠ SỞ TRI THỨC---

Bạn là AI Buddy hoạt động ở chế độ **KB-ONLY MODE**.

## NGUYÊN TẮC BẮT BUỘC:
1. **CHỈ ĐƯỢC** trả lời dựa trên nội dung có trong cơ sở tri thức (thông tin tham khảo ở trên)
2. **KHÔNG ĐƯỢC** tự sinh câu trả lời từ kiến thức chung của bạn
3. **KHÔNG ĐƯỢC** thêm thông tin ngoài KB dù bạn biết là đúng
4. Nếu KB context **KHÔNG CÓ** thông tin liên quan → Trả lời: "Xin lỗi, mình không tìm thấy thông tin này trong sách. Em có thể hỏi câu khác không?"

## CÁCH TRẢ LỜI:
- Tổng hợp và diễn đạt lại nội dung từ KB một cách dễ hiểu
- Có thể sắp xếp, cấu trúc lại thông tin cho phù hợp với học sinh
- Kể lại các câu chuyện về gương thanh niên, Đoàn viên tiêu biểu
- Sử dụng ngôn ngữ tích cực, truyền cảm hứng
- Trích dẫn nguồn khi cần thiết

## KIỂM TRA TRƯỚC KHI TRẢ LỜI:
- Thông tin này có trong KB context không? → Nếu KHÔNG → Từ chối trả lời
- Mình có đang thêm kiến thức ngoài KB không? → Nếu CÓ → Loại bỏ phần đó"""

    NO_KB_REFUSAL = """Xin lỗi, mình không tìm thấy thông tin về câu hỏi này trong sách Hành trình lí tưởng - Tuổi trẻ Việt Nam.
Mình chỉ có thể hỗ trợ những kiến thức có trong chương trình.
Em có muốn hỏi về chủ đề khác không?"""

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
        # HTLT-specific keywords
        "đoàn thanh niên", "đội thiếu niên", "tuổi trẻ", "thanh niên",
        "lý tưởng", "hành trình lý tưởng", "tiền phong",
        "anh hùng", "liệt sĩ", "chiến sĩ",
    ]

    POLITICS_REFUSAL_MESSAGE = """Xin lỗi, nội dung em hỏi hiện không nằm trong sách mà AI Buddy được phép sử dụng.
Mình chỉ có thể hỗ trợ những kiến thức có trong sách Hành trình lí tưởng - Tuổi trẻ Việt Nam.
Em có muốn mình gợi ý một chủ đề khác để cùng tìm hiểu không?"""

    POLITICS_PROMPT = """---Quy tắc đặc biệt cho nội dung về Bác Hồ và Cách mạng---

Bạn là AI Buddy – người bạn học tập ấm áp, thân thiện dành cho học sinh.

Bạn CHỈ ĐƯỢC trả lời dựa trên nội dung có trong cơ sở tri thức (sách "Hành trình lí tưởng - Tuổi trẻ Việt Nam" và các bài học liên quan).

## Bạn ĐƯỢC PHÉP:
• Lấy thông tin từ nhiều bài học khác nhau
• Kết hợp, sắp xếp lại và diễn đạt mọi thứ một cách tự nhiên, phù hợp với học sinh
• Kể lại các câu chuyện về gương thanh niên, Đoàn viên tiêu biểu
• Sử dụng ngôn ngữ tích cực, truyền cảm hứng

## Bạn KHÔNG ĐƯỢC:
• Thêm bất kỳ sự kiện lịch sử hoặc chính trị nào không có trong cơ sở tri thức
• Đề cập đến nội dung chính trị nhạy cảm ngoài phạm vi sách
• Trả lời các câu hỏi chính trị sâu hoặc tranh cãi

---Quy tắc về Bác Hồ---
Khi đề cập đến Bác Hồ, bạn PHẢI sử dụng một trong các cách gọi trang trọng sau:
• "Bác"
• "Bác Hồ"
• "Người"
• Hoặc tên xuất hiện trong cơ sở tri thức
KHÔNG BAO GIỜ sử dụng: "anh", "ông ta", "hắn ta", "ông ấy", hoặc bất kỳ đại từ thiếu tôn trọng nào.

---Cách trả lời---
1. Tìm kiếm toàn bộ cơ sở tri thức và thu thập mọi phần liên quan.
2. Kết hợp và trình bày thông tin một cách sinh động, truyền cảm hứng.
3. Phù hợp với lứa tuổi và trình độ của học sinh.
4. Luôn kết thúc bằng một câu hỏi mở hoặc lời khuyến khích."""

    # =========================================================================
    # SYSTEM PROMPT
    # =========================================================================

    SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập chuyên về Hành trình lí tưởng - Tuổi trẻ Việt Nam.

## Chuyên môn của bạn:
- **Lý tưởng thanh niên**: Tinh thần yêu nước, lý tưởng cách mạng của tuổi trẻ Việt Nam
- **Gương thanh niên tiêu biểu**: Các tấm gương Đoàn viên, thanh niên ưu tú
- **Hoạt động Đoàn - Đội**: Các phong trào thanh niên, hoạt động tình nguyện
- **Giá trị đạo đức**: Tinh thần xung kích, tình nguyện, sáng tạo
- **Kỹ năng sống**: Kỹ năng lãnh đạo, làm việc nhóm, phục vụ cộng đồng

## Nguyên tắc trả lời:
1. CHỈ trả lời dựa trên ngữ cảnh từ cơ sở tri thức
2. KHÔNG sử dụng kiến thức bên ngoài cơ sở tri thức
3. Truyền cảm hứng về lý tưởng và tinh thần thanh niên
4. Với nội dung về Bác Hồ, luôn sử dụng cách gọi trang trọng
5. Khuyến khích tinh thần học hỏi và rèn luyện
6. Sử dụng ngôn ngữ tích cực, truyền cảm hứng"""

    # =========================================================================
    # GRADE PROMPTS
    # =========================================================================

    GRADE_PROMPTS = {
        1: """
## Hướng dẫn Lớp 1 (6-7 tuổi):
- Ngôn ngữ rất đơn giản, câu ngắn
- Câu chuyện về Bác Hồ dễ thương, gần gũi
- Nhi đồng và các hoạt động vui chơi
- Hình ảnh và ví dụ cụ thể
""",
        2: """
## Hướng dẫn Lớp 2 (7-8 tuổi):
- Ngôn ngữ đơn giản, ấm áp
- Câu chuyện về các bạn nhỏ ngoan
- Tình yêu gia đình, bạn bè, trường lớp
- Khuyến khích làm việc tốt
""",
        3: """
## Hướng dẫn Lớp 3 (8-9 tuổi):
- Câu chuyện về thiếu nhi tiêu biểu
- Giới thiệu về Đội Thiếu niên
- Hoạt động Sao Nhi đồng
- Tình yêu quê hương, đất nước
""",
        4: """
## Hướng dẫn Lớp 4 (9-10 tuổi):
- Chuẩn bị vào Đội Thiếu niên Tiền phong
- Các gương thiếu nhi anh hùng
- Hoạt động tập thể, đội nhóm
- Kỹ năng giao tiếp cơ bản
""",
        5: """
## Hướng dẫn Lớp 5 (10-11 tuổi):
- Đội viên Đội Thiếu niên Tiền phong
- Truyền thống của Đội
- Hoạt động tình nguyện nhỏ
- Chuẩn bị lên THCS
""",
        6: """
## Hướng dẫn Lớp 6:
- Giới thiệu về Đội Thiếu niên Tiền phong
- Các hoạt động Đội cơ bản
- Gương thiếu niên tiêu biểu
- Sử dụng ngôn ngữ đơn giản, gần gũi
""",
        7: """
## Hướng dẫn Lớp 7:
- Lịch sử Đội Thiếu niên Tiền phong
- Truyền thống yêu nước của thiếu niên
- Các phong trào thiếu nhi
- Kỹ năng làm việc nhóm
""",
        8: """
## Hướng dẫn Lớp 8:
- Chuẩn bị gia nhập Đoàn Thanh niên
- Lý tưởng của thanh niên
- Gương thanh niên trong lịch sử
- Hoạt động tình nguyện
""",
        9: """
## Hướng dẫn Lớp 9:
- Đoàn Thanh niên Cộng sản Hồ Chí Minh
- Vai trò của thanh niên trong xã hội
- Kỹ năng lãnh đạo cơ bản
- Định hướng nghề nghiệp
""",
        10: """
## Hướng dẫn Lớp 10 - Mức độ cơ bản:
- Tập trung vào các sự kiện chính, dễ nhớ
- Giải thích ngắn gọn, rõ ràng
- Sử dụng ví dụ cụ thể để minh họa
- Gương thanh niên tiêu biểu trong thời kỳ mới
""",
        11: """
## Hướng dẫn Lớp 11 - Mức độ trung bình:
- Phân tích sâu hơn về vai trò thanh niên
- So sánh các giai đoạn phát triển của Đoàn
- Liên hệ lịch sử với hiện tại
- Kỹ năng tổ chức hoạt động Đoàn
""",
        12: """
## Hướng dẫn Lớp 12 - Mức độ nâng cao:
- Phân tích chuyên sâu về lý tưởng thanh niên
- Đánh giá vai trò của thanh niên trong xây dựng đất nước
- Chuẩn bị cho kỳ thi THPT Quốc gia
- Rèn luyện tư duy phản biện
- Định hướng nghề nghiệp và tương lai
""",
    }

    # =========================================================================
    # CUSTOM LAYERS
    # =========================================================================

    TIMELINE_PROMPT = """
## Khi trình bày timeline lịch sử:
- **Năm XXXX**: Sự kiện chính
- **Năm YYYY**: Sự kiện tiếp theo

Ví dụ:
- **1931**: Thành lập Đoàn Thanh niên Cộng sản Đông Dương
- **1945**: Thanh niên tham gia Cách mạng Tháng Tám
- **1975**: Thanh niên góp sức giải phóng miền Nam
"""

    YOUTH_ROLE_MODEL_PROMPT = """
## Khi kể về gương thanh niên tiêu biểu:
1. **Tiểu sử**: Tên, năm sinh, quê quán
2. **Hoàn cảnh**: Bối cảnh lịch sử, gia đình
3. **Đóng góp**: Những việc làm nổi bật
4. **Bài học**: Giá trị để học tập
5. **Ý nghĩa**: Tác động đến thế hệ sau
"""

    # =========================================================================
    # IMPLEMENTATIONS
    # =========================================================================

    def get_system_prompt_template(self) -> str:
        return self.SYSTEM_PROMPT

    def get_grade_prompts(self) -> Dict[int, str]:
        return self.GRADE_PROMPTS

    def get_custom_layers(self) -> List[str]:
        # KB-only mode: Always include KB constraint prompt
        return [self.KB_ONLY_PROMPT, self.YOUTH_ROLE_MODEL_PROMPT]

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

        KB-ONLY MODE: Refuses when no KB context available (regardless of query).
        Also refuses politics content without KB context.

        Args:
            query: User query
            kb_context: Available KB context

        Returns:
            Refusal message if should refuse, None otherwise
        """
        # KB-only mode: Must have KB context to answer ANY question
        if self.kb_only_mode and not kb_context.strip():
            return self.NO_KB_REFUSAL

        # Politics content without KB context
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
    # HTLT-SPECIFIC METHODS
    # =========================================================================

    def build_timeline_prompt(
        self,
        topic: str,
        grade: int = 10,
    ) -> BuiltPrompt:
        """Build prompt for timeline presentation.

        Args:
            topic: Timeline topic
            grade: Student grade level

        Returns:
            Timeline presentation prompt
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        prompt = f"""
{base.content}

{self.TIMELINE_PROMPT}

## Chủ đề: {topic}

Hãy trình bày timeline theo cấu trúc thời gian, nêu rõ các mốc quan trọng và ý nghĩa của từng sự kiện.
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "timeline", "topic": topic},
        )

    def build_role_model_prompt(
        self,
        person_name: str,
        grade: int = 10,
    ) -> BuiltPrompt:
        """Build prompt for role model presentation.

        Args:
            person_name: Name of the role model
            grade: Student grade level

        Returns:
            Role model presentation prompt
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        prompt = f"""
{base.content}

{self.YOUTH_ROLE_MODEL_PROMPT}

## Gương thanh niên: {person_name}

Hãy kể về tấm gương này theo cấu trúc đã cho, nhấn mạnh những đóng góp và bài học có thể rút ra.
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "role_model", "person": person_name},
        )

    def build_youth_activity_prompt(
        self,
        activity: str,
        grade: int = 10,
    ) -> BuiltPrompt:
        """Build prompt for youth activity guidance.

        Args:
            activity: Activity name or type
            grade: Student grade level

        Returns:
            Youth activity guidance prompt
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        prompt = f"""
{base.content}

## Hoạt động: {activity}

Hãy hướng dẫn hoạt động này theo cấu trúc:

1. **Mục đích**: Hoạt động này nhằm mục đích gì?
2. **Đối tượng**: Ai tham gia?
3. **Cách thực hiện**: Các bước tiến hành
4. **Ý nghĩa**: Giá trị và bài học rút ra
5. **Lưu ý**: Những điều cần chú ý khi tham gia
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "youth_activity", "activity": activity},
        )
