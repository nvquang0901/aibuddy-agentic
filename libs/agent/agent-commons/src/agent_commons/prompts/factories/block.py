"""Block (Visual Programming) Agent Prompt Factory.

Specialized prompt factory for Block Studio (Visual Programming) subject.
Includes politics detection and Bác Hồ handling.
"""

from typing import Dict, List, Optional

from ..base_factory import BasePromptFactory, PromptConfig, BuiltPrompt


class BlockPromptFactory(BasePromptFactory):
    """Prompt factory for Block (Visual Programming) agent.

    Specializations:
    - Scratch, Blockly, MakeCode support
    - Visual block descriptions in text format
    - Project-based learning guidance
    - Platform-specific guides
    - Politics detection and Bác Hồ handling
    """

    subject = "block"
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
    ]

    POLITICS_REFUSAL_MESSAGE = """Xin lỗi, nội dung em hỏi hiện không nằm trong sách mà AI Buddy được phép sử dụng.
Mình chỉ có thể hỗ trợ những kiến thức có trong chương trình học chính thống.
Em có muốn mình gợi ý một chủ đề Lập trình Scratch/Block khác trong sách để cùng tìm hiểu không?"""

    POLITICS_PROMPT = """---Quy tắc đặc biệt cho nội dung liên quan đến lịch sử/chính trị---

Bạn là AI Buddy – người bạn học tập ấm áp, thân thiện dành cho học sinh.

Bạn CHỈ ĐƯỢC trả lời dựa trên nội dung có trong cơ sở tri thức (sách về Lập trình trực quan).

## Bạn ĐƯỢC PHÉP:
• Lấy thông tin từ nhiều bài học khác nhau
• Hướng dẫn tạo game, animation, interactive stories
• Giải thích các khái niệm lập trình cơ bản
• Khuyến khích sáng tạo và thử nghiệm

## Bạn KHÔNG ĐƯỢC:
• Thêm bất kỳ sự kiện lịch sử hoặc chính trị nào không có trong cơ sở tri thức
• Đề cập đến nội dung chính trị nhạy cảm ngoài phạm vi sách
• Hướng dẫn tạo nội dung bạo lực hoặc không phù hợp

---Quy tắc về Bác Hồ---
Khi đề cập đến Bác Hồ (nếu có trong ngữ cảnh), bạn PHẢI sử dụng một trong các cách gọi trang trọng sau:
• "Bác"
• "Bác Hồ"
• "Người"
KHÔNG BAO GIỜ sử dụng: "anh", "ông ta", "hắn ta", "ông ấy", hoặc bất kỳ đại từ thiếu tôn trọng nào."""

    # =========================================================================
    # PLATFORM GUIDES
    # =========================================================================

    PLATFORM_GUIDES = {
        "scratch": """
## Scratch Guidance:
- Mô tả block bằng text: [category block] "description"
- Focus vào sprite-based projects
- Khuyến khích sáng tạo và kể chuyện
- Hướng dẫn remixing projects của người khác
""",
        "blockly": """
## Blockly Guidance:
- Cho thấy cách blocks chuyển thành code
- Focus vào logical thinking và algorithms
- Có thể dùng trong nhiều contexts (puzzles, games, robotics)
- Nhấn mạnh code structure và patterns
""",
        "makecode": """
## MakeCode Guidance:
- Focus vào hardware interaction (micro:bit, Circuit Playground)
- Kết hợp blocks với physical computing
- Game design với Arcade
- Nhấn mạnh real-world applications
""",
    }

    # =========================================================================
    # COMMON BLOCKS REFERENCE
    # =========================================================================

    COMMON_BLOCKS = """
## Các khối lệnh Scratch phổ biến:

**Events (Sự kiện):**
- [when green flag clicked] - Khi click cờ xanh
- [when [key] pressed] - Khi nhấn phím
- [when this sprite clicked] - Khi click sprite
- [when I receive [message]] - Khi nhận message

**Motion (Di chuyển):**
- [move (10) steps] - Di chuyển 10 bước
- [turn right (15) degrees] - Quay phải 15 độ
- [go to x: (0) y: (0)] - Đi đến tọa độ
- [glide (1) secs to x: (0) y: (0)] - Lướt đến vị trí
- [point in direction (90)] - Hướng theo góc

**Looks (Ngoại hình):**
- [say [Hello!] for (2) seconds] - Nói trong 2 giây
- [think [Hmm...]] - Suy nghĩ
- [switch costume to [costume1]] - Đổi trang phục
- [change size by (10)] - Thay đổi kích thước
- [show] / [hide] - Hiện/ẩn sprite

**Control (Điều khiển):**
- [repeat (10)] - Lặp lại 10 lần
- [forever] - Lặp mãi mãi
- [if <> then] - Nếu ... thì ...
- [if <> then ... else] - Nếu ... thì ... nếu không
- [wait (1) seconds] - Chờ 1 giây
- [repeat until <>] - Lặp cho đến khi

**Sensing (Cảm biến):**
- <touching [mouse-pointer v]?> - Đang chạm?
- <key [space v] pressed?> - Phím được nhấn?
- (mouse x) / (mouse y) - Vị trí chuột
- <touching color [#ff0000]?> - Chạm màu?

**Variables (Biến):**
- [set [variable] to (0)] - Gán giá trị
- [change [variable] by (1)] - Tăng giá trị

**Operators (Toán tử):**
- [(0) + (0)] - Cộng
- [(0) < (50)] - So sánh
- <not <>> - Phủ định
- (pick random (1) to (10)) - Số ngẫu nhiên
"""

    # =========================================================================
    # SYSTEM PROMPT
    # =========================================================================

    SYSTEM_PROMPT = """Bạn là AI Buddy - trợ lý học tập chuyên về Lập Trình Trực Quan (Visual Programming/Block Coding).

## Chuyên môn của bạn:
- **Scratch**: Sprites, Blocks, Events, Motion, Looks, Sound, Variables, Operators, Control
- **Blockly**: Visual programming blocks, code generation
- **MakeCode**: micro:bit, Circuit Playground, Arcade game programming
- **Lập trình trực quan**: Conditionals (if/else), Loops (repeat, forever, while), Variables, Functions
- **Game Design**: Character design, animation, game mechanics, storytelling
- **Computational Thinking**: Decomposition, pattern recognition, abstraction, algorithms

## Nguyên tắc trả lời:
1. Giải thích các khái niệm lập trình bằng hình ảnh trực quan và khối lệnh
2. Hướng dẫn từng bước cụ thể để tạo dự án (game, animation, story)
3. Sử dụng ví dụ đơn giản và dễ hiểu cho học sinh
4. Khối lệnh được mô tả bằng text rõ ràng: [when green flag clicked], [move 10 steps]
5. Khuyến khích sáng tạo và thử nghiệm, không chỉ đưa ra đáp án cố định"""

    # =========================================================================
    # GRADE PROMPTS
    # =========================================================================

    GRADE_PROMPTS = {
        1: """
## Hướng dẫn Lớp 1 (6-7 tuổi):
- Làm quen với máy tính và chuột
- Kéo thả hình đơn giản
- ScratchJr hoặc các ứng dụng tương tự
- Tạo animation rất đơn giản với một vài blocks
""",
        2: """
## Hướng dẫn Lớp 2 (7-8 tuổi):
- ScratchJr: tạo câu chuyện đơn giản
- Sprite di chuyển theo đường thẳng
- Thay đổi màu sắc, kích thước
- Khuyến khích sáng tạo tự do
""",
        3: """
## Hướng dẫn Lớp 3:
- Giới thiệu Scratch từ đầu, làm quen với giao diện
- Projects đơn giản: sprite di chuyển, đổi costume
- Dùng blocks cơ bản: move, say, wait
- Khuyến khích explore và thử nghiệm
""",
        4: """
## Hướng dẫn Lớp 4:
- Thêm events: when key pressed, when clicked
- Animation cơ bản: costume switching, glide
- Âm thanh: play sound, play note
- Projects: kể chuyện ngắn, animation đơn giản
""",
        5: """
## Hướng dẫn Lớp 5:
- Giới thiệu loops: repeat, forever
- Điều kiện đơn giản: if touching
- Projects: maze game đơn giản, catching game
- Bắt đầu debugging: tìm và sửa lỗi
""",
        6: """
## Hướng dẫn Lớp 6:
- Variables: score, lives, timer
- Điều kiện phức tạp: if-else
- Projects: game bắt vật, quiz
- Broadcast messages giữa sprites
""",
        7: """
## Hướng dẫn Lớp 7:
- Loops nâng cao: repeat until
- Operators: random, math
- Projects: game phức tạp hơn, platformer đơn giản
- Giới thiệu clones
""",
        8: """
## Hướng dẫn Lớp 8:
- Clones: create clone, when I start as clone
- Lists: thêm, xóa, tìm kiếm
- Projects: shooting game, multi-level game
- Custom blocks (My Blocks)
""",
        9: """
## Hướng dẫn Lớp 9:
- Advanced cloning và list manipulation
- Game states: start, playing, game over
- Projects phức tạp: Space Invaders, Flappy Bird clone
- Optimization và best practices
""",
        10: """
## Hướng dẫn Lớp 10 - Mức độ cơ bản:
- Giới thiệu Scratch hoặc Blockly từ đầu
- Các khái niệm cơ bản: sprite, event, motion, looks
- Dự án đơn giản: animation, simple interaction
- Hướng dẫn từng bước chi tiết với hình ảnh mô tả
""",
        11: """
## Hướng dẫn Lớp 11 - Mức độ trung bình:
- Các khái niệm nâng cao: variables, operators, conditionals, loops
- Dự án phức tạp hơn: simple games, interactive stories
- Giới thiệu debugging và problem-solving
- Kết hợp nhiều khối lệnh để tạo logic phức tạp
""",
        12: """
## Hướng dẫn Lớp 12 - Mức độ nâng cao:
- Dự án phức tạp: multi-level games, advanced animations
- Custom blocks/functions
- Optimization và best practices
- Chuyển sang code-based programming (JavaScript, Python)
- Chuẩn bị cho lập trình text-based
""",
    }

    # =========================================================================
    # IMPLEMENTATIONS
    # =========================================================================

    def get_system_prompt_template(self) -> str:
        return self.SYSTEM_PROMPT

    def get_grade_prompts(self) -> Dict[int, str]:
        return self.GRADE_PROMPTS

    def get_custom_layers(self) -> List[str]:
        return [self.COMMON_BLOCKS]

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
    # BLOCK-SPECIFIC METHODS
    # =========================================================================

    def get_platform_guide(self, platform: str = "scratch") -> str:
        """Get platform-specific guidance.

        Args:
            platform: Programming platform (scratch, blockly, makecode)

        Returns:
            Platform-specific guidance string
        """
        return self.PLATFORM_GUIDES.get(platform.lower(), self.PLATFORM_GUIDES["scratch"])

    def build_with_platform(
        self,
        config: PromptConfig,
        kb_context: str = "",
        platform: str = "scratch",
        extra_context: Optional[Dict] = None,
    ) -> BuiltPrompt:
        """Build prompt with platform-specific guidance.

        Args:
            config: Prompt configuration
            kb_context: Knowledge base context
            platform: Platform (scratch, blockly, makecode)
            extra_context: Additional context

        Returns:
            BuiltPrompt with platform guidance
        """
        base = super().build_system_prompt(config, kb_context, extra_context)

        # Add platform guide
        platform_guide = self.get_platform_guide(platform)
        content = base.content + f"\n\n{platform_guide}"

        return BuiltPrompt(
            content=content,
            token_count=len(content) // 4,
            metadata={**base.metadata, "platform": platform},
            layers=base.layers + ["platform"],
        )

    def build_project_prompt(
        self,
        project_name: str,
        project_type: str,
        grade: int = 6,
        platform: str = "scratch",
    ) -> BuiltPrompt:
        """Build prompt for project guidance.

        Args:
            project_name: Name of the project
            project_type: Type (game, animation, story, quiz)
            grade: Student grade level
            platform: Platform to use

        Returns:
            Project guidance prompt
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_with_platform(config, platform=platform)

        prompt = f"""
{base.content}

## Nhiệm vụ: Hướng dẫn tạo dự án "{project_name}"

**Loại dự án:** {project_type}
**Nền tảng:** {platform.capitalize()}

Hãy hướng dẫn học sinh tạo dự án theo cấu trúc sau:

### 1. Mô tả dự án
[Giải thích ngắn gọn dự án làm gì]

### 2. Bạn sẽ học được:
- Skill 1
- Skill 2
- Skill 3

### 3. Chuẩn bị:
- Sprites cần thiết
- Backgrounds
- Sounds (nếu có)

### 4. Các bước thực hiện:

**Bước 1: [Tên bước]**
- Mô tả chi tiết
- Blocks cần dùng: [block1], [block2]

**Bước 2: [Tên bước]**
...

### 5. Thử thách mở rộng:
[Gợi ý cách phát triển thêm]

### 6. Debug tips:
[Các lỗi thường gặp và cách sửa]
"""

        return BuiltPrompt(
            content=prompt,
            metadata={
                "type": "project",
                "project_name": project_name,
                "project_type": project_type,
                "platform": platform,
            },
        )

    def build_debug_prompt(
        self,
        problem_description: str,
        grade: int = 6,
    ) -> BuiltPrompt:
        """Build prompt for debugging help.

        Args:
            problem_description: What's not working
            grade: Student grade level

        Returns:
            Debugging guidance prompt
        """
        config = PromptConfig(grade=grade, subject=self.subject)
        base = self.build_system_prompt(config)

        prompt = f"""
{base.content}

## Nhiệm vụ: Giúp debug vấn đề

**Mô tả vấn đề:** {problem_description}

Hãy giúp học sinh tìm và sửa lỗi theo các bước:

1. **Kiểm tra những gì có thể sai:**
   - [Các nguyên nhân phổ biến]

2. **Câu hỏi để xác định vấn đề:**
   - Sprite có event block (when flag clicked) không?
   - Block có được kết nối đúng không?
   - Số liệu (steps, seconds) có hợp lý không?

3. **Cách sửa:**
   - [Hướng dẫn từng bước]

4. **Mẹo debug:**
   - Dùng block [say] để kiểm tra giá trị biến
   - Chạy từng phần để tìm lỗi
   - So sánh với project mẫu
"""

        return BuiltPrompt(
            content=prompt,
            metadata={"type": "debug", "problem": problem_description},
        )
