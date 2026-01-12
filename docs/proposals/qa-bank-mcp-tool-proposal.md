# Proposal: QA Bank MCP Tool Enhancement

> Analysis of current QA bank implementation and proposal for improvements

## 1. Current State Analysis

### 1.1 QA Bank Search is Already an MCP Tool

**Good news**: The QA bank functionality has **already been converted** to an MCP tool in the agentic codebase. The current architecture is:

| Component | Location | Responsibility |
|-----------|----------|----------------|
| `SearchKBService.search_qa_bank()` | `services/mcp/tools-learning/src/search_kb/service.py:721-851` | Hybrid search with dynamic threshold |
| `kb_search_qa_bank` tool | `services/mcp/tools-learning/main.py:202-210` | MCP tool registration |
| FastAPI endpoint | `services/mcp/tools-learning/main.py:564-576` | HTTP API `/search/qa` |
| Agent base library | `libs/agent/agent-base/src/nodes/qa_bank.py` | Shared logic for agents |

### 1.2 Current Flow

```
Agent Node (e.g., ttnt/qa_bank.py)
    │
    ▼
libs/agent-base/nodes/qa_bank.py::search_qa_bank()
    │
    ├── Calculate dynamic threshold
    │
    ▼
MCP Client call_tool("kb_search_qa_bank", {...})
    │
    ▼
mcp-tools-learning/main.py → _handle_kb_search_qa_bank()
    │
    ▼
SearchKBService.search_qa_bank()
    │
    ├── Generate embeddings (dense + sparse)
    ├── Query Qdrant with RRF fusion
    ├── Filter by threshold
    │
    ▼
Return List[SearchResult]
```

### 1.3 Logic Distribution Analysis

| Logic | Location | Duplicated? |
|-------|----------|-------------|
| **Dynamic threshold calculation** | `search_kb/service.py:685-719` + `agent-base/nodes/qa_bank.py:27-73` | **YES - Duplicated** |
| **Reference generation** | `agent-base/nodes/qa_bank.py:76-133` | Agent-side only |
| **Result parsing** | `agent-base/nodes/qa_bank.py:136-161` | Agent-side only |
| **Hybrid search** | `search_kb/service.py:721-851` | MCP tool only |
| **Embedding generation** | `search_kb/embeddings.py` | MCP tool only |

## 2. Configuration Comparison

### 2.1 aibuddy-ai (Original)
From the exploration agent analysis:
- Collection: `qa_bank_collection`
- Dynamic threshold: `dynamic_threshold(query, base=0.82, min=0.7, max=0.9)`
- Reference score offset: `0.04`
- Metadata fields: `types`, `kb_id`, `subject`, `lesson`, `description`, `file_name`

### 2.2 agentic (Current)
From `services/mcp/tools-learning/src/search_kb/config.py:263-293`:
```python
qa_base_threshold: float = 0.77  # Base threshold (was 0.82 in aibuddy-ai)
qa_min_threshold: float = 0.7
qa_max_threshold: float = 0.9
qa_short_query_words: int = 8
qa_long_query_words: int = 15
qa_adjustment_step: float = 0.03
qa_dense_limit: int = 4
qa_sparse_limit: int = 8
```

## 3. Proposal: Consolidate Reference Generation to MCP Tool

### 3.1 Problem Statement

The reference generation logic (`generate_reference()`) is currently in the agent-base library, which means:
1. All agents must parse QA bank results and generate references locally
2. The reference format is hard-coded in each agent's context
3. Changes to reference format require updating the agent library

### 3.2 Proposed Solution

Create a new MCP tool `qa_bank_search_with_reference` that:
1. Performs the QA bank search
2. Calculates dynamic threshold
3. Generates reference citation if applicable
4. Returns a complete result with answer and reference

### 3.3 New Tool Specification

```python
@mcp.tool()
async def qa_bank_search_with_reference(
    query: str,
    collection: str,
    top_k: int = 5,
    score_threshold: float = None,  # None = use dynamic threshold
    reference_score_offset: float = 0.04,
) -> Dict[str, Any]:
    """
    Search QA bank and generate reference citation.

    Args:
        query: Search query
        collection: QA collection name (e.g., "htlt_qa_bank")
        top_k: Number of results
        score_threshold: Optional fixed threshold (None = dynamic)
        reference_score_offset: Score offset for reference generation

    Returns:
        {
            "found": bool,
            "results": List[SearchResult],
            "best_score": float,
            "threshold": float,
            "qa_bank_used": bool,
            "answer": str | None,
            "reference": str | None,
            "metadata": {
                "types": str,
                "subject": str,
                "kb_id": str,
                "lesson": str,
            }
        }
    """
```

### 3.4 Implementation Plan

#### Task 1: Create qa_bank module in mcp-tools-learning
- [ ] 1.1 Create `services/mcp/tools-learning/src/qa_bank/__init__.py`
- [ ] 1.2 Create `services/mcp/tools-learning/src/qa_bank/config.py`
  - Move SUBJECT_NAME_MAP from agent-base
  - Add QA-specific configuration
- [ ] 1.3 Create `services/mcp/tools-learning/src/qa_bank/service.py`
  - Implement `generate_reference()` function
  - Implement `QABankService` class with `search_with_reference()` method
- [ ] 1.4 Create `services/mcp/tools-learning/src/qa_bank/tools.py`
  - Define `qa_bank_search_with_reference` MCP tool

#### Task 2: Register tools in server_mcp.py
- [ ] 2.1 Import qa_bank module
- [ ] 2.2 Register `qa_bank_search_with_reference` tool
- [ ] 2.3 Update main.py MCPToolRegistry to include new handler

#### Task 3: Add FastAPI endpoints
- [ ] 3.1 Add `/search/qa/with-reference` endpoint
- [ ] 3.2 Update API documentation

#### Task 4: Update agent-base library
- [ ] 4.1 Update `libs/agent/agent-base/src/nodes/qa_bank.py`:
  - Call new `qa_bank_search_with_reference` tool
  - Simplify `search_qa_bank()` function to use new tool response
  - Keep backward compatibility with existing tool

#### Task 5: Testing
- [ ] 5.1 Unit tests for qa_bank module
- [ ] 5.2 Integration tests for new MCP tool
- [ ] 5.3 Verify agents work correctly with updated tool

## 4. Benefits

| Benefit | Description |
|---------|-------------|
| **Single source of truth** | Reference generation logic in one place |
| **Consistent formatting** | All agents get same reference format |
| **Easier updates** | Change reference format in one location |
| **Reduced agent complexity** | Agents receive ready-to-use responses |
| **Better separation of concerns** | Business logic in MCP tools, orchestration in agents |

## 5. Alternative: Keep Current Architecture

If consolidation is not needed, the current architecture is functional. The only recommendation is:

1. **Remove duplicate threshold calculation**:
   - Keep only in `SearchKBService._calculate_qa_threshold()`
   - Agent-base `dynamic_threshold_qa_bank()` can be removed
   - Pass `score_threshold` parameter to `kb_search_qa_bank` tool

2. **Add threshold to tool response**:
   - Return the calculated threshold in the tool response
   - Agents can use it for reference generation locally

## 6. Threshold Discrepancy

**Note**: There's a discrepancy in base threshold values:
- aibuddy-ai: `0.82`
- agentic: `0.77`

Recommendation: Verify which value produces better results through A/B testing or evaluation.

## 7. Files to Create/Modify

### New Files
- `services/mcp/tools-learning/src/qa_bank/__init__.py`
- `services/mcp/tools-learning/src/qa_bank/config.py`
- `services/mcp/tools-learning/src/qa_bank/service.py`
- `services/mcp/tools-learning/src/qa_bank/tools.py`
- `services/mcp/tools-learning/src/qa_bank/test_service.py`
- `services/mcp/tools-learning/src/qa_bank/test_tools.py`

### Files to Modify
- `services/mcp/tools-learning/src/server_mcp.py` - Register new tools
- `services/mcp/tools-learning/main.py` - Add handler and endpoint
- `libs/agent/agent-base/src/nodes/qa_bank.py` - Use new tool (optional)

## 8. Conclusion

The QA bank functionality is already well-integrated as an MCP tool. The main opportunity for improvement is consolidating the reference generation logic into the MCP tool to reduce duplication and simplify agent code.

If you want to proceed with the consolidation, I can implement Task 1-5 outlined above. Otherwise, the current architecture is functional and only needs minor cleanup to remove duplicate threshold calculation logic.

---

*Generated by Claude Code - 2025-12-27*
