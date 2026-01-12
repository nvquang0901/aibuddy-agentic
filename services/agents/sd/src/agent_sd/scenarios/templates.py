"""Scenario templates for SD agent."""

from typing import Dict, Optional

# Scenario templates for different topics and age groups
SCENARIO_TEMPLATES = {
    "safety": {
        "6-8": {
            "traffic": """
Khi đi bộ qua đường, em cần nhớ 3 điều:
1. Dừng lại ở lề đường
2. Nhìn trái, phải, trái
3. Chỉ đi khi không có xe

Khi đi xe buýt:
- Đợi xe dừng hẳn mới lên/xuống
- Ngồi yên trên ghế
- Không chơi đùa, không thò đầu ra ngoài cửa sổ
""",
            "stranger": """
Quy tắc an toàn với người lạ:
1. Không đi theo người lạ
2. Không nhận đồ từ người lạ
3. Nói "KHÔNG" và chạy về nhà/trường
4. Kể ngay cho người lớn đáng tin cậy

Ai là người đáng tin cậy?
- Bố mẹ, ông bà
- Thầy cô giáo
- Bác bảo vệ trường
""",
        },
        "9-11": {
            "internet": """
An toàn trên Internet:

1. Bảo vệ thông tin cá nhân:
   - Không chia sẻ địa chỉ nhà, số điện thoại
   - Không đăng ảnh nhạy cảm
   - Mật khẩu phải mạnh và giữ bí mật

2. Khi gặp người lạ online:
   - Không gặp mặt người chỉ quen qua mạng
   - Nói với bố mẹ nếu ai đó làm em khó chịu
   - Chặn và báo cáo nếu bị quấy rối

3. Nội dung an toàn:
   - Tránh nội dung bạo lực, không phù hợp tuổi
   - Kiểm tra nguồn thông tin trước khi tin
""",
            "emergency": """
Xử lý tình huống khẩn cấp:

Khi có người bị thương:
1. Giữ bình tĩnh
2. Gọi người lớn gần nhất
3. Gọi 115 (cấp cứu) hoặc 114 (cứu hỏa)
4. Không di chuyển người bị thương nếu không cần thiết

Khi bị lạc:
1. Đứng yên tại chỗ an toàn
2. Nhớ địa chỉ/số điện thoại bố mẹ
3. Nhờ người có trẻ em hoặc nhân viên cửa hàng giúp đỡ
4. Không đi theo người lạ
""",
        },
        "12-14": {
            "cyberbullying": """
Phòng chống bắt nạt trên mạng:

Nếu bạn là nạn nhân:
1. Không trả đũa - không phản hồi tin nhắn khiêu khích
2. Thu thập bằng chứng - chụp màn hình các tin nhắn
3. Chặn người bắt nạt
4. Báo cáo cho nền tảng mạng xã hội
5. Nói với người lớn đáng tin cậy

Nếu bạn chứng kiến:
1. Không tham gia hoặc chia sẻ nội dung bắt nạt
2. Hỗ trợ nạn nhân - gửi tin nhắn động viên riêng
3. Báo cáo hành vi bắt nạt
4. Khuyến khích nạn nhân tìm kiếm sự giúp đỡ
""",
        },
    },
    "social": {
        "6-8": {
            "making_friends": """
Cách kết bạn mới:

1. Mỉm cười và chào hỏi
2. Giới thiệu tên của mình
3. Hỏi: "Bạn thích chơi gì?"
4. Mời cùng chơi: "Mình chơi cùng nhé!"
5. Chia sẻ đồ chơi
6. Lắng nghe khi bạn nói

Khi bạn từ chối chơi cùng:
- Đừng buồn quá
- Hỏi bạn khác
- Có thể lần sau bạn ấy sẽ chơi cùng
""",
        },
        "9-11": {
            "teamwork": """
Làm việc nhóm hiệu quả:

Chuẩn bị:
1. Lắng nghe ý kiến của mọi người
2. Chia công việc công bằng dựa trên khả năng
3. Đặt mục tiêu và thời hạn rõ ràng

Trong quá trình:
1. Giao tiếp thường xuyên
2. Giúp đỡ bạn gặp khó khăn
3. Hoàn thành phần việc của mình đúng hạn
4. Tôn trọng ý kiến khác biệt

Khi có xung đột:
1. Nói chuyện bình tĩnh
2. Lắng nghe quan điểm của nhau
3. Tìm giải pháp cùng có lợi
4. Nhờ giúp đỡ nếu không tự giải quyết được
""",
        },
        "12-14": {
            "conflict_resolution": """
Giải quyết xung đột:

Bước 1 - Nhận diện xung đột:
- Xung đột là gì? Về vấn đề gì?
- Ai liên quan?
- Cảm xúc của mỗi người?

Bước 2 - Giao tiếp không bạo lực:
- Sử dụng câu "Tôi": "Tôi cảm thấy... khi..."
- Tránh đổ lỗi hoặc công kích cá nhân
- Lắng nghe tích cực - không ngắt lời

Bước 3 - Tìm giải pháp:
- Mỗi người đề xuất giải pháp
- Đánh giá ưu/nhược điểm của mỗi phương án
- Chọn giải pháp mà cả hai đều chấp nhận được

Bước 4 - Hành động và theo dõi:
- Thực hiện thỏa thuận
- Kiểm tra sau một thời gian
- Điều chỉnh nếu cần
""",
        },
    },
    "emotional": {
        "6-8": {
            "emotions": """
Nhận biết và xử lý cảm xúc:

Các cảm xúc cơ bản:
- Vui: Mỉm cười, muốn chơi đùa
- Buồn: Khóc, muốn một mình
- Giận: Mặt nóng, muốn la hét
- Sợ: Run rẩy, tim đập nhanh

Khi buồn:
1. Nói với người lớn
2. Vẽ hoặc viết về cảm giác
3. Ôm thú bông
4. Nghe nhạc vui

Khi giận:
1. Đếm đến 10
2. Thở sâu 3 lần
3. Đi ra ngoài
4. Nói "Mình đang giận" thay vì la hét
""",
        },
        "9-11": {
            "stress_management": """
Quản lý căng thẳng và áp lực:

Nhận biết căng thẳng:
- Khó ngủ hoặc ngủ quá nhiều
- Đau đầu, đau bụng
- Khó tập trung
- Cáu gắt dễ dàng

Cách giảm căng thẳng:

1. Thể chất:
   - Vận động 30 phút mỗi ngày
   - Ngủ đủ 8-10 tiếng
   - Ăn uống lành mạnh

2. Tinh thần:
   - Viết nhật ký cảm xúc
   - Thực hành hít thở sâu
   - Làm điều bạn thích

3. Xã hội:
   - Chia sẻ với bạn bè, gia đình
   - Tham gia hoạt động nhóm
   - Xin giúp đỡ khi cần

Khi căng thẳng quá mức:
- Nói với thầy cô, bố mẹ
- Có thể cần gặp tư vấn viên
""",
        },
        "12-14": {
            "self_esteem": """
Xây dựng lòng tự trọng:

Hiểu về bản thân:
1. Điểm mạnh của bạn là gì?
2. Bạn giỏi về điều gì?
3. Giá trị nào quan trọng với bạn?
4. Bạn muốn trở thành người như thế nào?

Thực hành tự trọng:

1. Nói chuyện tích cực với bản thân:
   - Thay "Mình không làm được" → "Mình sẽ cố gắng"
   - Thay "Mình tệ quá" → "Mình có thể học hỏi từ lỗi này"

2. Đặt mục tiêu thực tế:
   - Chia mục tiêu lớn thành bước nhỏ
   - Ghi nhận tiến bộ
   - Ăn mừng thành công

3. Chăm sóc bản thân:
   - Dành thời gian cho sở thích
   - Giữ gìn sức khỏe
   - Tạo ranh giới lành mạnh

4. Xây dựng mối quan hệ tích cực:
   - Kết bạn với người hỗ trợ, tích cực
   - Tránh những người làm bạn cảm thấy tồi tệ
   - Cho và nhận sự giúp đỡ

Khi gặp thất bại:
- Thất bại là cơ hội học hỏi, không phải dấu hiệu bạn tệ
- Mọi người đều mắc lỗi
- Điều quan trọng là bạn đứng dậy và tiếp tục
""",
        },
    },
}


def get_scenario_template(
    topic: str,
    age_group: str,
    subtopic: Optional[str] = None
) -> Optional[str]:
    """Get scenario template for topic and age group.

    Args:
        topic: Topic category (safety, social, emotional)
        age_group: Age group (6-8, 9-11, 12-14, 15-17)
        subtopic: Optional subtopic key

    Returns:
        Template string or None
    """
    if topic not in SCENARIO_TEMPLATES:
        return None

    if age_group not in SCENARIO_TEMPLATES[topic]:
        # Try to find closest age group
        available_ages = list(SCENARIO_TEMPLATES[topic].keys())
        if not available_ages:
            return None
        # Use the first available age group as fallback
        age_group = available_ages[0]

    templates = SCENARIO_TEMPLATES[topic][age_group]

    if subtopic and subtopic in templates:
        return templates[subtopic]

    # Return first template if no subtopic specified
    if templates:
        return next(iter(templates.values()))

    return None
