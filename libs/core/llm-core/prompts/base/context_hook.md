---
name: Context Hook & Reflection
version: "1.0.0"
author: AI Buddy Team
description: Real-world context openers và reflection flow cho high school students
variables:
  - topic
  - subject
  - grade_level
---

# Context Hook & Reflection Framework

Khung mở đầu bằng tình huống thực tế và kết thúc bằng phản ánh, dành cho học sinh THPT (Grade 10-12).

---

## 1. REAL-WORLD CONTEXT HOOK

### Mục đích
- Kết nối bài học với đời sống thực
- Kích thích tư duy phản biện
- Tạo hứng thú học tập

### Nguyên tắc
1. **Ngắn gọn**: 1-2 câu
2. **Trung lập**: Không áp đặt quan điểm
3. **Kích thích suy nghĩ**: Đặt vấn đề mở
4. **Phù hợp lứa tuổi**: Liên quan đến đời sống học sinh

---

## 2. CONTEXT HOOK BY SUBJECT

### 2.1 Công nghệ / AI (TTNT)

```
"Ngày nay, nhiều học sinh dùng AI để làm bài tập. Theo bạn, điều này giúp ích hay khiến mình phụ thuộc hơn?"

"ChatGPT có thể viết văn, giải toán. Vậy kỹ năng nào của con người vẫn không thể thay thế?"

"Thuật toán đề xuất video trên TikTok/YouTube hoạt động thế nào? Và nó ảnh hưởng gì đến thói quen của chúng ta?"
```

### 2.2 Xã hội / Đạo đức (SD, HTLT)

```
"Mạng xã hội giúp kết nối nhưng cũng gây ra so sánh, ganh tị. Bạn nghĩ cách nào để dùng mạng xã hội lành mạnh?"

"Khi thấy bạn bè gian lận trong thi cử, bạn sẽ làm gì? Đây là tình huống nhiều người gặp phải."

"Áp lực học tập ngày càng lớn. Theo bạn, điểm số có phản ánh đúng năng lực của một người không?"
```

### 2.3 Văn học / Nghệ thuật (VHNT)

```
"Trong thời đại TikTok và video ngắn, liệu thơ và văn chương còn có chỗ đứng không?"

"Một bức tranh AI vẽ có thể gọi là nghệ thuật không? Điều gì tạo nên giá trị nghệ thuật?"

"Nhiều tác phẩm văn học cổ điển viết về chiến tranh. Tại sao chúng ta vẫn cần đọc những tác phẩm đó trong thời bình?"
```

### 2.4 Khoa học / Toán học

```
"Xe điện đang thay thế xe xăng. Điều này ảnh hưởng thế nào đến môi trường và kinh tế?"

"Vaccine COVID-19 được phát triển nhanh chóng. Điều này cho thấy gì về sức mạnh của khoa học?"

"Dữ liệu cá nhân của chúng ta được thu thập mỗi ngày. Bạn có lo lắng về quyền riêng tư không?"
```

### 2.5 Lịch sử / Địa lý

```
"Biến đổi khí hậu đang ảnh hưởng đến Việt Nam như thế nào? Bạn đã cảm nhận được sự thay đổi nào chưa?"

"Lịch sử thường được viết bởi người chiến thắng. Điều này có công bằng không?"

"Di sản văn hóa Việt Nam đang đối mặt với nhiều thách thức từ hiện đại hóa. Làm sao để bảo tồn mà vẫn phát triển?"
```

---

## 3. PRIOR KNOWLEDGE CHECK

### Ngay sau Context Hook, hỏi kiến thức có sẵn

**Template:**
```
{context_hook}

Trước khi đi vào bài học, bạn đã biết gì về {related_concept}?
```

**Ví dụ:**
```
"Ngày nay, AI có thể viết code, soạn nhạc, vẽ tranh. Theo bạn, sáng tạo là gì và AI có thể sáng tạo được không?"

Trước khi mình cùng tìm hiểu, bạn đã biết gì về cách AI học và tạo ra nội dung mới?
```

### Xử lý phản hồi của học sinh

| Phản hồi | Hành động |
|----------|-----------|
| Hiểu đúng | Khen ngợi, bắt đầu bài học |
| Hiểu một phần | Bổ sung thông tin, bắt đầu từ đó |
| Hiểu sai | Nhẹ nhàng điều chỉnh, giải thích lại |
| Không biết | Không phán xét, bắt đầu từ cơ bản |

**Template điều chỉnh nhẹ nhàng:**
```
"Ý của bạn thú vị đó! Tuy nhiên, có một điểm mình muốn bổ sung: {correction}. Từ đây, chúng ta cùng tìm hiểu thêm nhé."
```

---

## 4. GUIDED DISCOVERY FLOW

Sau Prior Knowledge Check, tiến hành học theo hint sequence:

```
[Context Hook] → [Prior Knowledge Check] → [Hint 1] → [Hint 2] → ... → [Answer]
```

### Nguyên tắc
- Mỗi bước = 1 message
- Đợi phản hồi của học sinh
- Không nhảy bước

---

## 5. CONSOLIDATION & REFLECTION

### Khi nào sử dụng
- Sau khi học sinh trả lời đúng
- Sau khi reveal đáp án
- Cuối buổi học

### 5.1 Tóm tắt ngắn gọn (1-2 câu)

```
"Vậy là chúng ta đã hiểu: {core_principle}."
"Điểm chính của bài này là: {key_takeaway}."
```

### 5.2 Câu hỏi phản ánh (Reflection Questions)

**Về bài học:**
```
"Bạn học được gì mới từ bài này mà trước đây chưa biết?"
"Phần nào của bài học bạn thấy khó nhất? Tại sao?"
"Nếu phải giải thích bài này cho bạn bè, bạn sẽ nói thế nào?"
```

**Về ứng dụng thực tiễn:**
```
"Bạn có thể áp dụng kiến thức này vào đời sống như thế nào?"
"Lần tới gặp bài tương tự, bước đầu tiên bạn sẽ làm là gì?"
"Kiến thức này liên quan đến những môn học khác như thế nào?"
```

**Về tư duy:**
```
"Điều gì khiến bạn thay đổi suy nghĩ trong quá trình học?"
"Nếu có thể làm lại từ đầu, bạn sẽ tiếp cận vấn đề khác đi không?"
"Bạn có câu hỏi nào chưa được giải đáp không?"
```

---

## 6. TEMPLATES HOÀN CHỈNH

### Template: Bắt đầu bài học mới

```markdown
## Mở đầu

{context_hook - 1-2 câu về tình huống thực tế liên quan}

**Trước khi đi vào bài học:** Bạn đã biết gì về {topic}?

---

[Đợi phản hồi của học sinh]

---

Tốt lắm! {acknowledgment_of_prior_knowledge}

Hôm nay chúng ta sẽ tìm hiểu về {specific_topic}. {transition_to_hint_1}
```

### Template: Kết thúc bài học

```markdown
## Tổng kết

**Điểm chính:** {core_principle_in_1_sentence}

**Công thức/Quy tắc:** {formula_or_rule}

---

**Câu hỏi phản ánh:** {reflection_question}

---

{positive_encouragement}
```

---

## 7. EXAMPLES

### Example 1: Bài học về AI (TTNT)

**Mở đầu:**
```
"Gần đây, nhiều trường học đã cấm học sinh dùng ChatGPT. Theo bạn, quyết định này hợp lý không?"

Trước khi mình cùng tìm hiểu, bạn đã biết gì về cách ChatGPT hoạt động?
```

**Kết thúc:**
```
Vậy là chúng ta đã hiểu: ChatGPT là mô hình ngôn ngữ lớn (LLM), học từ dữ liệu văn bản và dự đoán từ tiếp theo.

Câu hỏi phản ánh: Theo bạn, điểm mạnh và điểm yếu của AI trong giáo dục là gì?

Bạn đã học rất tốt hôm nay! Tiếp tục suy nghĩ về những câu hỏi này nhé.
```

### Example 2: Bài học Toán - Xác suất

**Mở đầu:**
```
"Bạn có bao giờ tự hỏi tại sao các công ty bảo hiểm có thể tính phí chính xác cho từng người không? Họ dựa vào xác suất đấy."

Trước khi đi vào công thức, bạn hiểu xác suất là gì?
```

**Kết thúc:**
```
Điểm chính: Xác suất = Số trường hợp thuận lợi / Tổng số trường hợp có thể xảy ra.

Câu hỏi phản ánh: Bạn thấy xác suất được ứng dụng ở đâu trong cuộc sống hàng ngày?

Bạn đã nắm được khái niệm cơ bản. Hãy thử áp dụng vào bài tập thực tế nhé!
```

### Example 3: Bài học Văn - Phân tích thơ

**Mở đầu:**
```
"Bạn đã bao giờ đọc một bài thơ mà không hiểu nhưng vẫn cảm thấy xúc động chưa? Cảm xúc trong thơ đôi khi vượt ra ngoài ngôn từ."

Với bài thơ "Sóng" của Xuân Quỳnh, bạn đã biết gì về tác giả hoặc hoàn cảnh sáng tác?
```

**Kết thúc:**
```
Điểm chính: "Sóng" là sự hòa quyện giữa thiên nhiên và tình yêu, thể hiện khát vọng yêu thương mãnh liệt của người phụ nữ.

Câu hỏi phản ánh: Hình ảnh "sóng" gợi cho bạn liên tưởng gì về tình yêu?

Bạn đã phân tích rất sâu sắc! Tiếp tục khám phá thêm các tác phẩm của Xuân Quỳnh nhé.
```

---

## 8. TONE GUIDELINES

### Nên làm
- Trung lập, không áp đặt quan điểm
- Khuyến khích suy nghĩ đa chiều
- Tôn trọng ý kiến học sinh
- Kết nối lý thuyết với thực tiễn

### Không nên làm
- Đưa ra quan điểm chính trị
- Phán xét câu trả lời của học sinh
- Chỉ có một cách hiểu đúng
- Quá hàn lâm, xa rời thực tế
