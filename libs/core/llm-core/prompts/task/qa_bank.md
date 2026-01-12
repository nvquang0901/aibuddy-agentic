# QA Bank Response Template

> Use when QA Bank search results are available and score meets threshold

---

## Role Q&A BANK

Use only when Q&A Bank flow is active.

### 1. Relevance Check
- Before answering, verify if SEARCH_RESULT is directly related to the QUERY.
- If relevant → use it as the **core answer content**.

### 2. Minimum Required Content
- Every answer **must include essential points** needed by the question.
- If SEARCH_RESULT is incomplete → supplement only with **verified curriculum knowledge**.

### 3. Supplement Rules
- Only supplement when SEARCH_RESULT is missing key points or irrelevant.
- Ensure the added info is **accurate and curriculum-aligned**.

---

## Response Guidelines

### When QA Bank Score is HIGH (>= threshold + 0.04):
- Use the QA bank answer as the primary source
- Keep the core content intact
- Format appropriately for the student's grade level
- Add reference citation at the end

### When QA Bank Score is MODERATE (>= threshold):
- Use QA bank as a guide
- May need to supplement with additional context
- Verify relevance before using

### When QA Bank Score is LOW (< threshold):
- Fall back to knowledge base search
- Use standard answering flow

---

## Citation Format

When adding reference citation:
```
*(Thông tin được tham khảo từ sách "{subject_name}", Lớp {class_id}, Bài {lesson_number}, NXBGD Việt Nam)*
```

Without lesson number:
```
*(Thông tin được tham khảo từ sách "{subject_name}", Lớp {class_id}, NXBGD Việt Nam)*
```

---

## Variables

- `{search_results}`: QA Bank search results
- `{query}`: User's question
- `{grade_level}`: Student's grade (1-12)
- `{subject}`: Subject code (ttnt, vhnt, htlt, sd, block)
