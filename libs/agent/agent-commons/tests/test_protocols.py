"""Tests for centralized protocol definitions.

Tests protocol conformance and runtime checking.
"""

import pytest
from typing import Any, Dict, List, Optional

from agent_commons.core.protocols import (
    LLMCoreProtocol,
    MCPClientProtocol,
    GuardrailChainProtocol,
    MemoryManagerProtocol,
    PreprocessorProtocol,
    KnowledgeGraphProtocol,
)


class TestLLMCoreProtocol:
    """Tests for LLMCoreProtocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test that protocol can be checked at runtime."""
        class MockLLMCore:
            async def chat(self, messages: list, max_tokens: int = 1024) -> Any:
                return {"content": "test"}

        mock = MockLLMCore()
        assert isinstance(mock, LLMCoreProtocol)

    def test_non_conforming_class_fails(self):
        """Test that non-conforming class fails isinstance check."""
        class NotLLMCore:
            async def generate(self, messages: list) -> Any:
                return {}

        mock = NotLLMCore()
        assert not isinstance(mock, LLMCoreProtocol)


class TestMCPClientProtocol:
    """Tests for MCPClientProtocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test that protocol can be checked at runtime."""
        class MockMCPClient:
            async def list_tools(self) -> List[dict]:
                return []

            async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
                return {}

            async def list_resources(self) -> List[dict]:
                return []

            async def read_resource(self, uri: str) -> Any:
                return {}

            async def kb_search(self, query: str) -> Any:
                return []

            def list_all_tools(self) -> List[dict]:
                return []

            def get_tool_descriptions(self) -> str:
                return ""

        mock = MockMCPClient()
        assert isinstance(mock, MCPClientProtocol)


class TestGuardrailChainProtocol:
    """Tests for GuardrailChainProtocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test that protocol can be checked at runtime."""
        class MockGuardrail:
            async def check(self, state: Dict[str, Any], action: Dict[str, Any]) -> Any:
                return {"allowed": True}

        mock = MockGuardrail()
        assert isinstance(mock, GuardrailChainProtocol)


class TestMemoryManagerProtocol:
    """Tests for MemoryManagerProtocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test that protocol can be checked at runtime."""
        class MockMemoryManager:
            async def cache_kb_results(self, query: str, results: List[Dict[str, Any]]) -> None:
                pass

            async def get_cached_kb_results(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
                return []

            async def add_message(self, role: str, content: str) -> None:
                pass

            async def get_conversation_history(self, limit: int = 10) -> List[Dict[str, str]]:
                return []

            def start_episode(self, goal: str, context: Optional[Dict[str, Any]] = None) -> None:
                pass

            def end_episode(self, outcome: str = "success", metadata: Optional[Dict[str, Any]] = None) -> None:
                pass

            async def format_context_for_llm(self, query: str = "") -> str:
                return ""

        mock = MockMemoryManager()
        assert isinstance(mock, MemoryManagerProtocol)


class TestPreprocessorProtocol:
    """Tests for PreprocessorProtocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test that protocol can be checked at runtime."""
        class MockPreprocessor:
            async def preprocess(
                self,
                query: str,
                kb_id: int = 10,
                grade: int = 12,
                session_id: str = "",
            ) -> Dict[str, Any]:
                return {
                    "normalized_query": query.strip(),
                    "intent": "question_answering",
                    "kb_results": [],
                    "kb_context": "",
                }

        mock = MockPreprocessor()
        assert isinstance(mock, PreprocessorProtocol)


class TestKnowledgeGraphProtocol:
    """Tests for KnowledgeGraphProtocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test that protocol can be checked at runtime."""
        class MockKnowledgeGraph:
            def get_context(self, query: str) -> str:
                return ""

            def add_entity(self, entity_type: str, entity_id: str, properties: Dict[str, Any]) -> None:
                pass

            def add_relationship(
                self,
                source_id: str,
                target_id: str,
                relationship_type: str,
                properties: Optional[Dict[str, Any]] = None,
            ) -> None:
                pass

            def populate_from_kb_results(self, results: List[Dict[str, Any]]) -> None:
                pass

            def format_context_for_prompt(self, query: str) -> str:
                return ""

            def enrich_context(self, query: str) -> Dict[str, Any]:
                return {}

        mock = MockKnowledgeGraph()
        assert isinstance(mock, KnowledgeGraphProtocol)


class TestProtocolImports:
    """Tests for protocol import paths."""

    def test_import_from_core(self):
        """Test that protocols can be imported from core."""
        from agent_commons.core import (
            LLMCoreProtocol,
            MCPClientProtocol,
            GuardrailChainProtocol,
            MemoryManagerProtocol,
            PreprocessorProtocol,
            KnowledgeGraphProtocol,
        )
        assert LLMCoreProtocol is not None
        assert MCPClientProtocol is not None
        assert GuardrailChainProtocol is not None
        assert MemoryManagerProtocol is not None
        assert PreprocessorProtocol is not None
        assert KnowledgeGraphProtocol is not None

    def test_import_from_protocols(self):
        """Test that protocols can be imported from protocols module."""
        from agent_commons.core.protocols import (
            LLMCoreProtocol,
            MCPClientProtocol,
            GuardrailChainProtocol,
            MemoryManagerProtocol,
            PreprocessorProtocol,
            KnowledgeGraphProtocol,
        )
        assert LLMCoreProtocol is not None
        assert MCPClientProtocol is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
