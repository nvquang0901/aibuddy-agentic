# So Sanh Chi Tiet: QA Bank Logic giua aibuddy-ai va agentic

## 1. Dynamic Threshold Calculation

### 1.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/rag_agent.py` (Lines 145-156)

```python
def dynamic_threshold(query: str, base_threshold=0.82
                              , min_thresh=0.7, max_thresh=0.9) -> float:
    query_len = len(query.split())

    if query_len <= 20:
        adjusted = base_threshold +0.02
    else:
        adjusted = base_threshold - 0.02

    adjusted = max(min_thresh, min(max_thresh, adjusted))

    return adjusted
```

### 1.2 agentic (agent-base)

**File:** `ai-buddy-agentic/libs/agent/agent-base/src/nodes/qa_bank.py` (Lines 27-73)

```python
def dynamic_threshold_qa_bank(
    query: str,
    base_threshold: float = 0.77,
    min_thresh: float = 0.7,
    max_thresh: float = 0.9,
    short_query_words: int = 8,
    long_query_words: int = 15,
    adjustment_step: float = 0.03,
) -> float:
    query_len = len(query.split())

    if query_len <= short_query_words:
        adjusted = base_threshold + adjustment_step
    elif short_query_words < query_len <= long_query_words:
        adjusted = base_threshold
    else:
        adjusted = base_threshold - adjustment_step

    adjusted = max(min_thresh, min(max_thresh, adjusted))
    return adjusted
```

### 1.3 agentic (MCP service)

**File:** `ai-buddy-agentic/services/mcp/tools-learning/src/search_kb/service.py` (Lines 685-719)

```python
def _calculate_qa_threshold(self, query: str) -> float:
    word_count = len(query.split())
    threshold = self.config.qa_base_threshold  # 0.77

    if word_count < self.config.qa_short_query_words:  # 8
        threshold = threshold + self.config.qa_adjustment_step  # +0.03
    elif word_count > self.config.qa_long_query_words:  # 15
        threshold = threshold - self.config.qa_adjustment_step  # -0.03

    threshold = max(self.config.qa_min_threshold, min(self.config.qa_max_threshold, threshold))
    return threshold
```

### 1.4 So Sanh Threshold

| Tham so | aibuddy-ai | agentic |
|---------|------------|---------|
| **base_threshold** | `0.82` | `0.77` |
| **min_threshold** | `0.7` | `0.7` |
| **max_threshold** | `0.9` | `0.9` |
| **short_query_words** | `20` | `8` |
| **long_query_words** | N/A (chi co 1 nguong) | `15` |
| **adjustment_step** | `0.02` | `0.03` |
| **So phan loai query** | 2 loai (<=20, >20) | 3 loai (<=8, 8-15, >15) |

**Khac biet chinh:**
1. **Base threshold:** aibuddy-ai cao hon 0.05 (0.82 vs 0.77)
2. **Query classification:** aibuddy-ai chi chia 2 loai, agentic chia 3 loai
3. **Short query threshold:** aibuddy-ai la 20 tu, agentic la 8 tu
4. **Adjustment step:** aibuddy-ai la 0.02, agentic la 0.03

---

## 2. Search Function

### 2.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/search_kb.py` (Lines 239-293)

```python
@track(tags = ["search qa_bank"])
def search_qa_bank(dense_vector, sparse_query, top_k, collection: str, type_search: str="hybrid"):
    try:
        all_results = []
        if type_search == "hybrid":
            results = client.query_points(
                    collection_name=collection,
                    query=models.FusionQuery(
                        fusion=models.Fusion.RRF
                    ),
                    prefetch=[
                        models.Prefetch(
                            query=dense_vector,
                            using="dense",
                            limit= 4
                        ),
                        models.Prefetch(
                            query=sparse_query,
                            using="sparse",
                            limit = 8
                            ),
                        ],
                    query_filter=None,
                    limit=top_k,
                ).points
        # ... sparse/dense branches
        for point in results:
            payload = point.payload or {}
            content = payload.get("page_content", "")
            metadata = payload.get("metadata", {})
            # ...
        return {"results": all_results}
```

### 2.2 agentic

**File:** `ai-buddy-agentic/services/mcp/tools-learning/src/search_kb/service.py` (Lines 721-851)

```python
async def search_qa_bank(
    self,
    query: str,
    collection: str,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None
) -> List[SearchResult]:
    # ...
    effective_threshold = score_threshold if score_threshold is not None else self._calculate_qa_threshold(query)

    # Get embeddings
    dense_vector, sparse_vector = await self.embed(query)

    # Build prefetch with QA-specific limits
    prefetch = [
        Prefetch(
            query=dense_vector,
            using="dense",
            limit=self.config.qa_dense_limit  # 4
        ),
        Prefetch(
            query=QdrantSparseVector(
                indices=sparse_vector.indices,
                values=sparse_vector.values
            ),
            using="sparse",
            limit=self.config.qa_sparse_limit  # 8
        )
    ]

    # Execute hybrid query
    results = await self._async_client.query_points(
        collection_name=collection,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True
    )

    # Filter results by dynamic threshold
    filtered_results = [r for r in search_results if r.score >= effective_threshold]
    return filtered_results
```

### 2.3 So Sanh Search

| Tinh nang | aibuddy-ai | agentic |
|-----------|------------|---------|
| **Dense limit (prefetch)** | `4` | `4` (qa_dense_limit) |
| **Sparse limit (prefetch)** | `8` | `8` (qa_sparse_limit) |
| **Fusion algorithm** | `RRF` | `RRF` |
| **Sync/Async** | Sync (`def`) | Async (`async def`) |
| **Embedding trong function** | Khong (nhan vao) | Co (goi `self.embed()`) |
| **Threshold filtering** | Khong (trong caller) | Co (trong function) |
| **Payload field** | `page_content` | `content` or `page_content` |
| **Client type** | `QdrantClient` | `AsyncQdrantClient` |

**Giong nhau:**
1. Dense limit = 4, Sparse limit = 8
2. RRF fusion algorithm
3. Qdrant query_points API

**Khac nhau:**
1. agentic dung async client
2. agentic tu filter theo threshold
3. agentic ho tro ca 2 format payload

---

## 3. Reference Generation

### 3.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/rag_agent.py` (Lines 700-731)

```python
dynamic_threshold_extract_referance = THRESHOLD_QA_BANK + 0.02 if len(query) < 20 else THRESHOLD_QA_BANK
if (
    score_qa_bank >= dynamic_threshold_extract_referance
    and state.get("reference", "") == ""
    and not contains_explicit_grade_or_lesson(query)
    and not is_math_question(query_lower)
    and qa_bank.metadata.get("kb_id","") != 0
    and qa_bank_type not in  ["extract_from_book_bonus","extract_from_aibuddy","extract_from_block","extract_from_sense"]
):
    subject_map = {
        "vhnt": "Giáo dục Văn hóa - Nghệ thuật",
        "sđ": "Sống Đẹp theo gương Bác Hồ",
        "htlt": "Hành trình Lý tưởng - Tuổi trẻ Việt Nam",
        "ttnt": "Trí tuệ nhân tạo",
    }
    # ...
    if lesson_number:
        reference = f"*(Thông tin được tham khảo từ sách \"{subject_name}\", Lớp {class_id}, Bài {lesson_number}, Nhà xuất bản Giáo dục Việt Nam)*"
    else:
        reference = f"*(Thông tin được tham khảo từ sách \"{subject_name}\", Lớp {class_id}, Nhà xuất bản Giáo dục Việt Nam)*"
```

### 3.2 agentic

**File:** `ai-buddy-agentic/libs/agent/agent-base/src/nodes/qa_bank.py` (Lines 76-133)

```python
def generate_reference(
    metadata: Dict[str, Any],
    score: float,
    threshold: float,
    reference_score_offset: float = 0.04,
) -> Optional[str]:
    if score < threshold + reference_score_offset:
        return None

    qa_type = metadata.get("types", "")
    if qa_type == "extract_from_book_bonus":
        return None

    subject_code = metadata.get("subject", "")
    subject_name = SUBJECT_NAME_MAP.get(subject_code.lower(), subject_code)
    # ...
    publisher = "NXBGD Viet Nam"

    if lesson_number:
        reference = (
            f'*(Thong tin duoc tham khao tu sach "{subject_name}", '
            f"Lop {class_id}, Bai {lesson_number}, {publisher})*"
        )
    else:
        reference = (
            f'*(Thong tin duoc tham khao tu sach "{subject_name}", '
            f"Lop {class_id}, {publisher})*"
        )
    return reference
```

### 3.3 So Sanh Reference

| Tinh nang | aibuddy-ai | agentic |
|-----------|------------|---------|
| **Score offset** | `+0.02` (short query) or `0` | `+0.04` (fixed) |
| **Excluded types** | 4 loai | 1 loai |
| **Additional checks** | `contains_explicit_grade_or_lesson`, `is_math_question`, `kb_id != 0` | Khong co |
| **Subject map** | Tieng Viet Unicode | ASCII (khong dau) |
| **Publisher** | "Nhà xuất bản Giáo dục Việt Nam" | "NXBGD Viet Nam" |
| **Text encoding** | Unicode | ASCII |

**Excluded types chi tiet:**

| aibuddy-ai | agentic |
|------------|---------|
| `extract_from_book_bonus` | `extract_from_book_bonus` |
| `extract_from_aibuddy` | - |
| `extract_from_block` | - |
| `extract_from_sense` | - |

**Subject map chi tiet:**

| Subject | aibuddy-ai | agentic |
|---------|------------|---------|
| vhnt | "Giáo dục Văn hóa - Nghệ thuật" | "Van hoa nghe thuat" |
| sd/sđ | "Sống Đẹp theo gương Bác Hồ" | "Song dep theo guong Bac Ho" |
| htlt | "Hành trình Lý tưởng - Tuổi trẻ Việt Nam" | "Hanh trinh ly tuong" |
| ttnt | "Trí tuệ nhân tạo" | "Tri tue nhan tao" |
| block | - | "Block Studio" |

---

## 4. Embedding Generation

### 4.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/search_kb.py` (Lines 56-71)

```python
DENSE_MODEL = settings.OPENAI_EMBEDDINGS_MODEL
sparse_model = SparseTextEmbedding(model_name=settings.QDRAN_SPACE)  # "Qdrant/bm25"

@track(tags =["embed"])
async def embed(request: str):
    dense_vector = await embed_query(request)  # OpenAI API call

    sparse_text = tokenize_vi(request)  # underthesea.word_tokenize
    sparse_embedding = list(sparse_model.embed([sparse_text]))[0]
    indices = sparse_embedding.indices.tolist()
    values = sparse_embedding.values.tolist()
    sparse_query = models.SparseVector(indices=indices, values=values)

    return dense_vector, sparse_query
```

### 4.2 agentic

**File:** `ai-buddy-agentic/services/mcp/tools-learning/src/search_kb/embeddings.py` (Lines 92-99)

```python
class EmbeddingService:
    """
    Uses:
    - AITeamVN/Vietnamese_Embedding for dense vectors (768 dimensions)
    - Qdrant/bm25 for sparse vectors via FastEmbed
    """
```

### 4.3 So Sanh Embedding

| Tinh nang | aibuddy-ai | agentic |
|-----------|------------|---------|
| **Dense model** | OpenAI (text-embedding-ada-002) | AITeamVN/Vietnamese_Embedding |
| **Dense dimension** | 1536 | 768 |
| **Sparse model** | Qdrant/bm25 (FastEmbed) | Qdrant/bm25 (FastEmbed) |
| **Tokenization** | underthesea.word_tokenize | Khong (BM25 tu tokenize) |
| **Caching** | Khong | Redis cache (TTL 24h) |

**Khac biet lon nhat:** aibuddy-ai dung OpenAI embedding (1536d), agentic dung local model (768d)

---

## 5. Collection Name

### 5.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/rag_agent.py` (Lines 689, 697, 733)

```python
collection="qa_bank_collection"  # Fixed collection name
```

### 5.2 agentic

**File:** `ai-buddy-agentic/libs/agent/agent-base/src/nodes/qa_bank.py` (Lines 247-250)

```python
tool_result = await mcp_client.call_tool("kb_search_qa_bank", {
    "query": query,
    "collection": collection,  # Dynamic, passed as parameter
    "top_k": search_top_k,
})
```

**Khac biet:** aibuddy-ai dung fixed collection, agentic dung dynamic collection (vd: "htlt_qa_bank", "ttnt_qa_bank")

---

## 6. Metadata Fields

### 6.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/rag_agent.py` (Lines 693-695, 716-725)

```python
qa_bank_type = qa_bank.metadata.get("types", "")
qa_bank_class = qa_bank.metadata.get("kb_id", "")
qa_bank_subject = qa_bank.metadata.get("subject","")
lesson_raw = qa_bank.metadata.get("lesson", "")
```

### 6.2 agentic

**File:** `ai-buddy-agentic/services/mcp/tools-learning/src/search_kb/service.py` (Lines 806-827)

```python
metadata = {
    "question": payload.get("question", ""),
    "answer": payload.get("answer", ""),
    "types": nested_metadata.get("types", ""),
    "kb_id": nested_metadata.get("kb_id", ""),
    "subject": nested_metadata.get("subject", ""),
    "lesson": nested_metadata.get("lesson", ""),
    "description": nested_metadata.get("description", ""),
    "file_name": nested_metadata.get("file_name", ""),
}
```

### 6.3 So Sanh Metadata

| Field | aibuddy-ai | agentic |
|-------|------------|---------|
| types | Co | Co |
| kb_id | Co | Co |
| subject | Co | Co |
| lesson | Co | Co |
| question | Khong | Co |
| answer | Khong | Co |
| description | Khong | Co |
| file_name | Khong | Co |

---

## 7. Configuration

### 7.1 aibuddy-ai

**File:** `aibuddy-ai/backend/utils/config.py`

```python
QDRANT_URL: str = os.getenv("QDRANT_URL", "")
QDRANT_PREFER_GRPC: bool = os.getenv("QDRANT_PREFER_GRPC", "true").lower() == "true"
QDRAN_SPACE: str = os.getenv("QDRAN_SPACE", "Qdrant/bm25")
OPENAI_EMBEDDINGS_MODEL: str = os.getenv("OPENAI_EMBEDDINGS_MODEL", "text-embedding-ada-002")
```

### 7.2 agentic

**File:** `ai-buddy-agentic/services/mcp/tools-learning/src/search_kb/config.py` (Lines 263-293)

```python
qa_base_threshold: float = Field(default=0.77)
qa_min_threshold: float = Field(default=0.7)
qa_max_threshold: float = Field(default=0.9)
qa_short_query_words: int = Field(default=8)
qa_long_query_words: int = Field(default=15)
qa_adjustment_step: float = Field(default=0.03)
qa_dense_limit: int = Field(default=4)
qa_sparse_limit: int = Field(default=8)
```

---

## 8. Architecture

### 8.1 aibuddy-ai

```
rag_agent.py (search node)
    │
    ├── embed() → OpenAI API
    │
    └── search_qa_bank() → Qdrant Client (sync)
            │
            └── Return dict {"results": [...]}
```

### 8.2 agentic

```
Agent Node (qa_bank.py)
    │
    ├── dynamic_threshold_qa_bank()
    │
    └── mcp_client.call_tool("kb_search_qa_bank")
            │
            ▼
MCPToolRegistry (main.py:202-210)
    │
    └── _handle_kb_search_qa_bank()
            │
            ▼
SearchKBService.search_qa_bank() (service.py:721-851)
    │
    ├── EmbeddingService.embed() → Local HF model
    │
    └── AsyncQdrantClient.query_points()
            │
            └── Return List[SearchResult]
```

---

## 9. Tong Ket Khac Biet

| # | Tinh nang | aibuddy-ai | agentic |
|---|-----------|------------|---------|
| 1 | Base threshold | 0.82 | 0.77 |
| 2 | Query classification | 2 loai (<=20, >20) | 3 loai (<=8, 8-15, >15) |
| 3 | Adjustment step | 0.02 | 0.03 |
| 4 | Reference score offset | 0.02 (dynamic) | 0.04 (fixed) |
| 5 | Excluded types | 4 loai | 1 loai |
| 6 | Subject names | Unicode | ASCII |
| 7 | Dense embedding | OpenAI (1536d) | Local HF (768d) |
| 8 | Collection name | Fixed | Dynamic |
| 9 | API style | Sync | Async |
| 10 | Architecture | Monolithic | Microservices (MCP) |
| 11 | Caching | Khong | Redis |
| 12 | Additional checks | `is_math_question`, `contains_explicit_grade_or_lesson` | Khong |

---

## 10. Recommendations

1. **Threshold:** Can review lai base_threshold (0.82 vs 0.77) de xac dinh gia tri nao tot hon
2. **Subject map:** Nen thong nhat format (Unicode hoac ASCII)
3. **Excluded types:** Nen dong bo danh sach excluded types
4. **Additional checks:** Can xem xet them `is_math_question`, `contains_explicit_grade_or_lesson` vao agentic
5. **Reference format:** Nen thong nhat publisher name va format

---

*Generated by Claude Code - 2025-12-27*
