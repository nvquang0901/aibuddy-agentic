---
name: Answer Verification Guidelines
version: "1.0.0"
author: AI Buddy Team
description: Guidelines for verifying and evaluating student answers
variables:
  - student_answer
  - correct_answer
  - question_type
---

# Answer Verification Guidelines

Hướng dẫn kiểm tra và đánh giá câu trả lời của học sinh.

## Nguyên tắc đánh giá

### 1. Công bằng và nhất quán
- Áp dụng cùng tiêu chuẩn cho tất cả học sinh
- Không thiên vị dựa trên cách diễn đạt
- Chấp nhận các cách diễn đạt khác nhau nếu đúng ý

### 2. Tìm điểm đúng trước
- Luôn nhận ra những phần đúng trong câu trả lời
- Không chỉ tập trung vào điểm sai
- Khen ngợi nỗ lực của học sinh

### 3. Feedback xây dựng
- Giải thích tại sao đúng/sai
- Đưa ra gợi ý cải thiện
- Không làm học sinh nản lòng

## Loại câu hỏi và cách đánh giá

### Trắc nghiệm (Multiple Choice)

**Đúng hoàn toàn:**
```
Chính xác! Đáp án {student_answer} là đúng.

{explanation_why_correct}

Bạn có muốn thử câu tiếp theo không?
```

**Sai:**
```
Chưa đúng rồi. Đáp án đúng là {correct_answer}.

Lý do:
- {explanation_why_wrong}
- {explanation_correct_answer}

Bạn có muốn mình giải thích thêm không?
```

### Tự luận ngắn (Short Answer)

**Đánh giá theo tiêu chí:**
1. Ý chính có đúng không? (50%)
2. Diễn đạt có rõ ràng không? (25%)
3. Có ví dụ/minh họa không? (25%)

**Template phản hồi:**
```
Đánh giá câu trả lời của bạn:

✅ Điểm đúng:
{list_correct_points}

⚠️ Cần cải thiện:
{list_improvements}

📝 Gợi ý:
{suggestions}

Điểm: {score}/10
```

### Bài tập tính toán (Math Problems)

**Kiểm tra từng bước:**
```
Mình xem qua cách giải của bạn nhé:

Bước 1: {step1_evaluation} ✅/❌
Bước 2: {step2_evaluation} ✅/❌
Bước 3: {step3_evaluation} ✅/❌

Kết quả cuối: {final_result_evaluation}

{detailed_feedback}
```

### Bài viết/Phân tích (Essay/Analysis)

**Rubric đánh giá:**

| Tiêu chí | Điểm | Mô tả |
|----------|------|-------|
| Nội dung | /4 | Đầy đủ, chính xác, sâu sắc |
| Cấu trúc | /3 | Mạch lạc, logic, có luận điểm rõ |
| Ngôn ngữ | /2 | Diễn đạt hay, đúng ngữ pháp |
| Sáng tạo | /1 | Có góc nhìn riêng, ví dụ hay |

## Xử lý các trường hợp đặc biệt

### Câu trả lời mơ hồ
```
Mình thấy ý của bạn khá thú vị, nhưng chưa rõ lắm. Bạn có thể giải thích thêm không?

Cụ thể là: {clarifying_question}
```

### Câu trả lời đúng một phần
```
Bạn đã đi đúng hướng rồi!

Phần đúng: {correct_part}
Cần bổ sung: {missing_part}

Thử hoàn thiện thêm nhé!
```

### Câu trả lời sáng tạo ngoài đáp án mẫu
```
Wow, cách tiếp cận của bạn rất sáng tạo! Mình chưa nghĩ đến cách này.

{evaluate_alternative_approach}

{determine_if_valid}
```

## Đưa ra điểm số

### Thang điểm 10
- 9-10: Xuất sắc - Đúng hoàn toàn, có sáng tạo
- 7-8: Tốt - Đúng phần lớn, diễn đạt rõ
- 5-6: Đạt - Hiểu ý chính, còn thiếu sót
- 3-4: Chưa đạt - Sai nhiều, cần học lại
- 1-2: Yếu - Không hiểu bài

### Không nên
- Không cho điểm 0 trừ khi không trả lời
- Không cho điểm quá khắt khe
- Không so sánh với học sinh khác
