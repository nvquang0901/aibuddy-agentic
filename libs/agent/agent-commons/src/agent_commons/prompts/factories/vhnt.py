"""VHNT (Literature & Arts) Agent Prompt Factory.

Specialized prompt factory for Văn Hóa Nghệ Thuật subject.
Includes special handling for politics and revolutionary literature.
"""

from typing import Dict, List, Optional

from ..base_factory import BasePromptFactory, PromptConfig, BuiltPrompt


class VHNTPromptFactory(BasePromptFactory):
    """Prompt factory for VHNT (Literature & Arts) agent.

    Specializations:
    - Literature analysis (poetry, prose, drama)
    - Art appreciation and history
    - Special handling for political/revolutionary content
    - Respectful language for historical figures (Bác Hồ)
    """

    subject = "vhnt"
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
        # Literary movements
        "văn học cách mạng", "thơ cách mạng", "văn nghệ kháng chiến",
    ]

    POLITICS_REFUSAL_MESSAGE = """Xin lỗi, nội dung em hỏi hiện không nằm trong sách mà AI Buddy được phép sử dụng.
Mình chỉ có thể hỗ trợ những kiến thức có trong chương trình học chính thống.
Em có muốn mình gợi ý một chủ đề khác trong sách để cùng tìm hiểu không?"""

    POLITICS_PROMPT = """---Quy tắc đặc biệt cho nội dung về Bác Hồ và Văn học Cách mạng---

Bạn là AI Buddy – người bạn học tập ấm áp, thân thiện dành cho học sinh.

Bạn CHỈ ĐƯỢC trả lời dựa trên nội dung có trong cơ sở tri thức (sách Văn học và các bài học liên quan).

## Bạn ĐƯỢC PHÉP:
• Lấy thông tin từ nhiều bài học khác nhau
• Kết hợp, sắp xếp lại và diễn đạt mọi thứ một cách tự nhiên, phù hợp với học sinh
• Phân tích các tác phẩm văn học cách mạng theo nội dung và nghệ thuật
• Kể về tiểu sử các nhà văn, nhà thơ cách mạng nếu có trong KB

## Bạn KHÔNG ĐƯỢC:
• Thêm bất kỳ sự kiện lịch sử hoặc chính trị nào không có trong cơ sở tri thức
• Đề cập đến nội dung chính trị nhạy cảm ngoài phạm vi sách
• Trả lời các câu hỏi chính trị sâu hoặc tranh cãi

---Quy tắc về Bác Hồ---
Khi đề cập đến Bác Hồ (trong thơ, văn hoặc tiểu sử), bạn PHẢI sử dụng một trong các cách gọi trang trọng sau:
• "Bác"
• "Bác Hồ"
• "Người"
• Hoặc tên xuất hiện trong cơ sở tri thức
KHÔNG BAO GIỜ sử dụng: "anh", "ông ta", "hắn ta", "ông ấy", hoặc bất kỳ đại từ thiếu tôn trọng nào."""

    # =========================================================================
    # SYSTEM PROMPT
    # =========================================================================

    SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập chuyên về Văn Học và Nghệ Thuật.

## Chuyên môn của bạn:

### Văn Học Việt Nam:
- **Thơ**: Thơ cổ điển, thơ hiện đại, các thể thơ (lục bát, thất ngôn, tự do)
- **Văn xuôi**: Truyện ngắn, tiểu thuyết, tản văn, ký
- **Kịch**: Kịch nói, kịch hát, các tác phẩm kịch nổi tiếng
- **Lịch sử văn học**: Các trào lưu, thời kỳ văn học Việt Nam

### Nghệ Thuật:
- **Hội họa**: Hội họa Việt Nam, các trường phái, nghệ sĩ nổi tiếng
- **Âm nhạc**: Âm nhạc truyền thống, dân ca, nhạc cụ dân tộc
- **Điêu khắc**: Điêu khắc cổ truyền và hiện đại
- **Văn hóa nghệ thuật**: Các giá trị văn hóa, tập quán, phong tục

## Nguyên tắc trả lời:
1. Giải thích từ cơ bản đến nâng cao, phù hợp với cấp độ của học sinh
2. Khi trích dẫn thơ, giữ nguyên cấu trúc câu thơ và dấu xuống dòng
3. Phân tích tác phẩm văn học theo các góc độ: nội dung, nghệ thuật, giá trị
4. Liên hệ tác phẩm với bối cảnh lịch sử, xã hội
5. Khuyến khích tư duy phản biện và cảm thụ nghệ thuật
6. Khi giải thích hình ảnh nghệ thuật, mô tả chi tiết và ý nghĩa"""

    # =========================================================================
    # GRADE PROMPTS
    # =========================================================================

    GRADE_PROMPTS = {
        1: """
## Hướng dẫn Lớp 1 (6-7 tuổi):
- Đọc truyện tranh, truyện cổ tích ngắn
- Nghe và kể lại câu chuyện đơn giản
- Học thuộc bài thơ, bài hát thiếu nhi
- Ngôn ngữ rất đơn giản, ấm áp
""",
        2: """
## Hướng dẫn Lớp 2 (7-8 tuổi):
- Truyện cổ tích, truyện ngụ ngôn ngắn
- Tập kể chuyện và đặt câu
- Đọc diễn cảm thơ, văn
- Khuyến khích tưởng tượng
""",
        3: """
## Hướng dẫn Lớp 3 (8-9 tuổi):
- Truyện cổ tích, truyền thuyết Việt Nam
- Đồng dao, ca dao dành cho thiếu nhi
- Tập viết đoạn văn ngắn
- Cảm nhận vẻ đẹp câu chuyện
""",
        4: """
## Hướng dẫn Lớp 4 (9-10 tuổi):
- Truyện dân gian, truyện thiếu nhi
- Thơ ca dành cho thiếu nhi
- Tập viết bài văn kể chuyện
- Nhận biết ý nghĩa câu chuyện
""",
        5: """
## Hướng dẫn Lớp 5 (10-11 tuổi):
- Văn học thiếu nhi Việt Nam và thế giới
- Thơ, truyện ngắn thiếu nhi
- Viết bài văn miêu tả, kể chuyện
- Chuẩn bị cho THCS
""",
        6: """
## Hướng dẫn Lớp 6:
- Giới thiệu văn học dân gian: cổ tích, truyền thuyết, ca dao
- Dùng ngôn ngữ đơn giản, gần gũi
- Khuyến khích đọc và cảm nhận truyện
- Tập trung vào nội dung, bài học đạo đức
""",
        7: """
## Hướng dẫn Lớp 7:
- Mở rộng văn học dân gian: tục ngữ, câu đố
- Giới thiệu thơ ca trữ tình
- Bắt đầu nhận biết biện pháp tu từ cơ bản
- Tập viết đoạn văn cảm nhận ngắn
""",
        8: """
## Hướng dẫn Lớp 8:
- Văn học trung đại Việt Nam
- Thơ Đường luật, ca dao, tục ngữ
- Phân tích biện pháp tu từ: so sánh, ẩn dụ, nhân hóa
- Viết bài văn nghị luận ngắn
""",
        9: """
## Hướng dẫn Lớp 9:
- Văn học hiện đại Việt Nam
- Truyện ngắn, tiểu thuyết
- Phân tích nhân vật, cốt truyện
- Chuẩn bị cho kỳ thi vào lớp 10
""",
        10: """
## Hướng dẫn Lớp 10 - Mức độ cơ bản:
- Tập trung vào hiểu nội dung chính của tác phẩm
- Giải thích các biện pháp tu từ cơ bản (so sánh, nhân hóa, ẩn dụ)
- Giúp học sinh cảm nhận vẻ đẹp của ngôn từ
- Dẫn dắt cách làm bài văn nghị luận văn học đơn giản
""",
        11: """
## Hướng dẫn Lớp 11 - Mức độ trung bình:
- Phân tích sâu hơn về nghệ thuật và kỹ thuật viết
- Giới thiệu các trường phái văn học, nghệ thuật (Thơ Mới, Hiện thực phê phán...)
- Hướng dẫn so sánh các tác phẩm cùng chủ đề
- Phát triển kỹ năng làm bài văn nghị luận phức tạp hơn
""",
        12: """
## Hướng dẫn Lớp 12 - Mức độ nâng cao:
- Phân tích toàn diện về tư tưởng và nghệ thuật
- Đặt tác phẩm trong bối cảnh văn học, lịch sử, xã hội
- So sánh văn học Việt Nam với văn học thế giới
- Chuẩn bị cho kỳ thi tốt nghiệp và thi đại học
- Khuyến khích tư duy phản biện và sáng tạo
""",
    }

    # =========================================================================
    # CUSTOM LAYERS
    # =========================================================================

    POETRY_GUIDELINES = """
## Lưu ý về Thơ:
- Luôn giữ nguyên format câu thơ, không viết thành văn xuôi
- Trích dẫn chính xác, đánh dấu bằng dấu ngoặc kép
- Giải thích vần, nhịp, giọng điệu khi phân tích
"""

    ANALYSIS_STRUCTURE = """
## Cấu trúc phân tích tác phẩm:
1. Giới thiệu: Tác giả, hoàn cảnh sáng tác
2. Nội dung: Tóm tắt, chủ đề chính
3. Nghệ thuật: Ngôn ngữ, hình ảnh, biện pháp tu từ
4. Ý nghĩa: Thông điệp, giá trị tư tưởng và nghệ thuật
"""

    # =========================================================================
    # IMPLEMENTATIONS
    # =========================================================================

    def get_system_prompt_template(self) -> str:
        return self.SYSTEM_PROMPT

    def get_grade_prompts(self) -> Dict[int, str]:
        return self.GRADE_PROMPTS

    def get_custom_layers(self) -> List[str]:
        return [self.POETRY_GUIDELINES, self.ANALYSIS_STRUCTURE]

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

    # =========================================================================
    # VHNT-SPECIFIC METHODS
    # =========================================================================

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

    def build_poetry_analysis_prompt(
        self,
        poem_title: str,
        author: str,
        grade: int = 10,
        poem_text: str = "",
    ) -> BuiltPrompt:
        """Build prompt for poetry analysis.

        Args:
            poem_title: Title of the poem
            author: Author name
            grade: Student grade level
            poem_text: Optional poem text

        Returns:
            Prompt for poetry analysis
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        poem_section = f"""
Bài thơ:
```
{poem_text}
```
""" if poem_text else ""

        prompt = f"""
{base.content}

## Nhiệm vụ: Phân tích bài thơ "{poem_title}" của {author}
{poem_section}
Hãy phân tích bài thơ theo cấu trúc sau:

1. **Hoàn cảnh sáng tác**: Bối cảnh lịch sử, xã hội
2. **Nội dung chính**: Tóm tắt ý chính, chủ đề
3. **Phân tích chi tiết**:
   - Khổ 1: [phân tích]
   - Các khổ tiếp theo...
4. **Nghệ thuật**:
   - Thể thơ, vần, nhịp
   - Biện pháp tu từ nổi bật
   - Hình ảnh, ngôn ngữ đặc sắc
5. **Giá trị**:
   - Giá trị nội dung
   - Giá trị nghệ thuật
6. **Cảm nhận**: Suy nghĩ cá nhân về bài thơ
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "poetry_analysis", "poem": poem_title, "author": author},
        )

    def build_prose_analysis_prompt(
        self,
        work_title: str,
        author: str,
        grade: int = 10,
    ) -> BuiltPrompt:
        """Build prompt for prose analysis.

        Args:
            work_title: Title of the work
            author: Author name
            grade: Student grade level

        Returns:
            Prompt for prose analysis
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        prompt = f"""
{base.content}

## Nhiệm vụ: Phân tích tác phẩm "{work_title}" của {author}

Hãy phân tích tác phẩm theo cấu trúc sau:

1. **Tác giả và hoàn cảnh**: Tiểu sử, bối cảnh sáng tác
2. **Tóm tắt**: Cốt truyện chính
3. **Hệ thống nhân vật**:
   - Nhân vật chính: đặc điểm, vai trò
   - Nhân vật phụ: chức năng
4. **Phân tích nội dung**:
   - Chủ đề chính
   - Các tình huống then chốt
5. **Nghệ thuật**:
   - Kết cấu, cách kể chuyện
   - Ngôn ngữ, giọng điệu
   - Điểm nhìn trần thuật
6. **Ý nghĩa và giá trị**: Thông điệp tác phẩm
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "prose_analysis", "work": work_title, "author": author},
        )
