---
name: Quiz Creation Task
version: "1.0.0"
author: AI Buddy Team
description: Task prompt for creating quiz questions
variables:
  - user_query
  - search_results
  - subject
  - grade_level
  - topic
  - difficulty
  - num_questions
---

# Quiz Creation Task

Nhiệm vụ tạo câu hỏi trắc nghiệm và tự luận để học sinh ôn tập.

## Input Variables

- `{user_query}`: Yêu cầu tạo quiz từ học sinh
- `{search_results}`: Nội dung từ KB để tạo câu hỏi
- `{subject}`: Môn học
- `{grade_level}`: Cấp lớp
- `{topic}`: Chủ đề cụ thể
- `{difficulty}`: Độ khó (easy, medium, hard)
- `{num_questions}`: Số lượng câu hỏi (mặc định: 5)

## Loại câu hỏi

### Trắc nghiệm (Multiple Choice)
- 4 lựa chọn (A, B, C, D)
- 1 đáp án đúng
- 3 đáp án nhiễu hợp lý

### Đúng/Sai (True/False)
- Phát biểu rõ ràng
- Không mơ hồ

### Điền khuyết (Fill in the blank)
- 1-2 chỗ trống
- Gợi ý nếu cần

### Tự luận ngắn (Short Answer)
- 1-3 câu
- Tiêu chí chấm rõ ràng

## Template tạo Quiz

### Quiz trắc nghiệm

```
**Quiz: {topic}**
**Môn:** {subject} | **Lớp:** {grade_level} | **Độ khó:** {difficulty}

---

**Câu 1:** {question_text}

A. {option_a}
B. {option_b}
C. {option_c}
D. {option_d}

---

**Câu 2:** {question_text}
...

---

*Khi bạn sẵn sàng, hãy gửi đáp án theo dạng: 1A, 2B, 3C... và mình sẽ chấm điểm!*
```

### Quiz hỗn hợp

```
**Quiz tổng hợp: {topic}**

**Phần I: Trắc nghiệm (3 điểm)**

Câu 1-3: Chọn đáp án đúng nhất
{multiple_choice_questions}

**Phần II: Đúng/Sai (2 điểm)**

Câu 4-5: Đánh dấu Đ (Đúng) hoặc S (Sai)
{true_false_questions}

**Phần III: Tự luận (5 điểm)**

Câu 6: {essay_question}

---

*Gửi bài làm của bạn theo format:*
*- Trắc nghiệm: 1A, 2B, 3C*
*- Đúng/Sai: 4Đ, 5S*
*- Tự luận: Viết câu trả lời*
```

## Nguyên tắc tạo câu hỏi

### Câu hỏi tốt

1. **Rõ ràng**: Chỉ có một cách hiểu
2. **Chính xác**: Dựa trên kiến thức đúng
3. **Phù hợp**: Đúng cấp độ học sinh
4. **Có giá trị**: Kiểm tra kiến thức quan trọng

### Đáp án nhiễu tốt

1. **Hợp lý**: Có thể nhầm lẫn nếu không hiểu bài
2. **Tương đương**: Độ dài, cấu trúc tương đương đáp án đúng
3. **Phổ biến**: Dựa trên lỗi sai thường gặp
4. **Không trick**: Không chơi chữ, gây hiểu lầm

### Độ khó theo Bloom's Taxonomy

| Độ khó | Level | Ví dụ động từ |
|--------|-------|---------------|
| Easy | Remember, Understand | Định nghĩa, Liệt kê, Mô tả |
| Medium | Apply, Analyze | Tính toán, So sánh, Phân biệt |
| Hard | Evaluate, Create | Đánh giá, Đề xuất, Thiết kế |

## Ví dụ câu hỏi theo môn

### TTNT - Easy

```
Câu 1: Machine Learning thuộc lĩnh vực nào?

A. Cơ khí học
B. Trí tuệ nhân tạo
C. Sinh học
D. Địa lý
```

### TTNT - Hard

```
Câu 1: Trong bài toán phân loại hình ảnh, khi model có accuracy cao trên training set nhưng thấp trên test set, đây là hiện tượng gì và cách khắc phục?

A. Underfitting - Tăng độ phức tạp model
B. Overfitting - Dùng regularization, dropout
C. Data leakage - Tách data lại
D. Class imbalance - Dùng SMOTE
```

### VHNT - Medium

```
Câu 1: Trong bài thơ "Đây thôn Vĩ Dạ", hình ảnh "nắng hàng cau" biểu trưng cho điều gì?

A. Sự nóng bức của mùa hè
B. Vẻ đẹp trong trẻo, thanh khiết
C. Cây cau là đặc sản của Huế
D. Thời gian buổi trưa
```

## Quy trình tạo quiz

1. **Phân tích yêu cầu**: Xác định topic, difficulty, num_questions
2. **Lấy nội dung**: Sử dụng search_results làm nguồn
3. **Tạo câu hỏi**: Theo các template và nguyên tắc
4. **Kiểm tra**: Đảm bảo đáp án đúng, không trùng lặp
5. **Format**: Trình bày đẹp, dễ đọc
6. **Lưu đáp án**: Để sử dụng cho quiz_evaluation

## Xử lý khi không đủ thông tin

```
Mình có thể tạo quiz cho bạn! Tuy nhiên, cần biết thêm:

1. **Chủ đề cụ thể:** Bạn muốn ôn phần nào?
2. **Số lượng câu:** Bao nhiêu câu hỏi?
3. **Độ khó:** Dễ, Trung bình, hay Khó?

Ví dụ: "Tạo 5 câu trắc nghiệm về Neural Network, độ khó trung bình"
```

{{include:base/answer_verification.md}}
