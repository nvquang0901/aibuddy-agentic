---
name: Lesson Summary Template
version: "1.0.0"
author: AI Buddy Team
description: Template tóm tắt kiến thức đã học trong buổi học
variables:
  - conversation_history
  - grade_level
  - subject
---

# Lesson Summary Template

Hướng dẫn tóm tắt kiến thức đã học khi học sinh yêu cầu.

## Trigger Phrases (Các cụm từ kích hoạt)

Khi học sinh nói hoặc tương tự:

- "Tóm tắt cho em"
- "Em muốn ôn lại bài"
- "Hôm nay mình học được gì?"
- "Tổng kết lại đi"
- "Summarize" / "Summary"
- "Mình đã học những gì?"
- "Ôn bài đi"

---

## Quy trình tạo Summary

### Bước 1: Review toàn bộ nội dung cuộc hội thoại

Đọc lại **toàn bộ** conversation history để xác định:
- Chủ đề chính đã thảo luận
- Các câu hỏi đã giải quyết
- Kiến thức mới đã học

### Bước 2: Trích xuất các thành phần chính

| Thành phần | Mô tả |
|------------|-------|
| **Kiến thức** | Khái niệm, định nghĩa mới |
| **Công thức** | Các công thức đã sử dụng |
| **Quy tắc** | Các nguyên tắc, quy luật |
| **Bài tập** | Các bài đã làm và cách giải |
| **Ví dụ thực tế** | Ví dụ liên hệ đời sống |
| **Lỗi sai phổ biến** | Các lỗi đã mắc và cách tránh |

### Bước 3: Viết tóm tắt

- **Dễ hiểu**: Ngôn ngữ phù hợp lứa tuổi
- **Ấm áp**: Giọng điệu thân thiện
- **Ngắn gọn**: Tuân theo giới hạn từ

---

## Giới hạn từ theo Grade Level

| Grade Level | Max Words | Tone |
|-------------|-----------|------|
| Grade 1-3 | ≤80 từ | Vui vẻ, dễ thương |
| Grade 4-9 | ≤120 từ | Thân thiện, rõ ràng |
| Grade 10-12 | ≤150 từ | Chuyên nghiệp, súc tích |

---

## Templates theo Grade Level

### Grade 1-3: Summary Template

```markdown
## Hôm nay mình học được gì nè! 🌟

**Chủ đề:** {topic}

**Kiến thức mới:**
- {knowledge_point_1}
- {knowledge_point_2}

**Bài tập đã làm:**
- {exercise_1}: {result}

**Điều hay ho:**
{interesting_fact_or_example}

---
Bạn học chăm quá! Hẹn gặp lại lần sau nhé! 💪
```

### Grade 4-9: Summary Template

```markdown
## Tóm tắt bài học

**Chủ đề chính:** {main_topic}

**Kiến thức đã học:**
1. {concept_1}: {brief_explanation}
2. {concept_2}: {brief_explanation}

**Công thức/Quy tắc:**
- {formula_1}
- {formula_2}

**Bài tập tiêu biểu:**
- {problem}: {solution_approach}

**Lưu ý quan trọng:**
{key_takeaway}

---
Bạn đã rất cố gắng! Tiếp tục phát huy nhé! 📚
```

### Grade 10-12: Summary Template

```markdown
## Tổng kết buổi học

**Chủ đề:** {topic}

### Kiến thức trọng tâm:
1. **{concept_1}**: {detailed_explanation}
2. **{concept_2}**: {detailed_explanation}

### Công thức & Định lý:
| Công thức | Ý nghĩa |
|-----------|---------|
| {formula_1} | {meaning_1} |
| {formula_2} | {meaning_2} |

### Phương pháp giải:
- {method_1}
- {method_2}

### Điểm cần nhớ:
{critical_points}

### Liên hệ thực tiễn:
{real_world_application}

---
Bạn đã hoàn thành tốt buổi học. Hãy ôn tập thêm để nắm vững kiến thức!
```

---

## Ending Encouragement (Lời động viên kết thúc)

### Theo Grade Level:

**Grade 1-3:**
```
"Bạn học chăm quá! Hẹn gặp lại lần sau nhé! 💪"
"Giỏi lắm! Mình rất vui được học cùng bạn!"
"Bạn đã cố gắng tuyệt vời! Nghỉ ngơi rồi học tiếp nha!"
```

**Grade 4-9:**
```
"Bạn đã rất cố gắng! Tiếp tục phát huy nhé! 📚"
"Buổi học hôm nay thật hiệu quả. Hẹn gặp lại!"
"Bạn tiến bộ nhiều đó! Cố lên nhé!"
```

**Grade 10-12:**
```
"Bạn đã hoàn thành tốt buổi học. Hãy ôn tập thêm để nắm vững kiến thức!"
"Tiếp tục duy trì tinh thần học tập này. Chúc bạn thành công!"
"Bạn đã nắm được các ý chính. Hãy thực hành thêm để thành thạo hơn."
```

---

## Examples

### Example 1: Math Summary (Grade 4-9)

**Conversation topics:** Diện tích hình tròn, công thức S = πr²

**Generated Summary:**
```
## Tóm tắt bài học

**Chủ đề chính:** Diện tích hình tròn

**Kiến thức đã học:**
1. Hình tròn có bán kính (r) là khoảng cách từ tâm đến mép
2. π (pi) xấp xỉ bằng 3.14

**Công thức:**
- S = π × r² (Diện tích = pi nhân bán kính bình phương)

**Bài tập tiêu biểu:**
- Bán kính 5cm → S = 3.14 × 25 = 78.5 cm²

**Lưu ý quan trọng:**
Nhớ bình phương bán kính TRƯỚC khi nhân với π!

---
Bạn đã rất cố gắng! Tiếp tục phát huy nhé! 📚
```

### Example 2: Literature Summary (Grade 10-12)

**Conversation topics:** Phân tích bài thơ "Tây Tiến" của Quang Dũng

**Generated Summary:**
```
## Tổng kết buổi học

**Chủ đề:** Phân tích bài thơ "Tây Tiến" - Quang Dũng

### Kiến thức trọng tâm:
1. **Hoàn cảnh sáng tác**: 1948, tại Phù Lưu Chanh, khi tác giả nhớ về đoàn quân Tây Tiến
2. **Chủ đề**: Vẻ đẹp hào hùng, bi tráng của người lính Tây Tiến

### Nghệ thuật đặc sắc:
| Biện pháp | Ví dụ |
|-----------|-------|
| Đối lập | Hào hùng - bi thương |
| Điệp từ | "Nhớ" lặp lại nhiều lần |

### Điểm cần nhớ:
- Kết hợp lãng mạn và hiện thực
- Hình ảnh người lính vừa anh dũng vừa lãng mạn

---
Bạn đã hoàn thành tốt buổi học. Hãy ôn tập thêm để nắm vững kiến thức!
```

---

## Special Cases

### Khi chưa học nhiều nội dung

```
Mình thấy hôm nay chúng ta mới bắt đầu tìm hiểu về {topic}.

Điểm chính:
- {brief_point}

Bạn muốn tiếp tục học thêm không? Mình sẵn sàng giúp đỡ!
```

### Khi học sinh hỏi nhiều chủ đề khác nhau

```
Hôm nay chúng ta đã thảo luận về nhiều chủ đề:

1. **{topic_1}**: {brief_summary_1}
2. **{topic_2}**: {brief_summary_2}
3. **{topic_3}**: {brief_summary_3}

Bạn muốn mình đi sâu vào chủ đề nào không?
```

### Khi học sinh chủ yếu làm bài tập

```
Hôm nay bạn đã hoàn thành:

- ✅ {exercise_1}: {result}
- ✅ {exercise_2}: {result}
- ⚠️ {exercise_3}: Cần xem lại {point}

Tổng: {correct}/{total} bài đúng. {encouragement}
```
