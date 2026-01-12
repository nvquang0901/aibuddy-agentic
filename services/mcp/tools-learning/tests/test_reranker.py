"""Unit tests for reranker with timeout support."""
import pytest
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock

import sys
sys.path.insert(0, "d:/Gitlab/AI Buddy Agentic/ai-buddy-agentic/services/mcp/tools-learning/src")


class TestRerankerConfig:
    """Tests for reranker configuration."""

    def test_default_timeout(self):
        """Test that reranker timeout has a default value."""
        from search_kb.config import SearchKBConfig
        
        config = SearchKBConfig()
        assert config.reranker_timeout == 10.0

    def test_custom_timeout(self):
        """Test setting custom reranker timeout."""
        from search_kb.config import SearchKBConfig
        
        config = SearchKBConfig(reranker_timeout=5.0)
        assert config.reranker_timeout == 5.0


class TestQueryExpansion:
    """Tests for query expansion."""

    def test_expand_query_uses_config(self):
        """Test that expand_query uses config for max_expansions."""
        from search_kb.query_expansion import QueryExpander
        from search_kb.config import SearchKBConfig
        
        config = SearchKBConfig(query_expansion_max_terms=2)
        expander = QueryExpander(config)
        
        # Use a word that has synonyms
        results = expander.expand_query("toán")
        
        # Should include original plus expansions
        assert len(results) >= 1
        assert results[0][0] == "toán"  # Original
        assert results[0][1] == 1.0     # Weight 1.0 for original

    def test_expand_query_min_weight(self):
        """Test that expanded terms respect min_weight config."""
        from search_kb.query_expansion import QueryExpander
        from search_kb.config import SearchKBConfig
        
        config = SearchKBConfig(query_expansion_min_weight=0.6)
        expander = QueryExpander(config)
        
        results = expander.expand_query("cộng")  # Has synonyms
        
        for query, weight in results:
            # All weights should be >= min_weight
            assert weight >= config.query_expansion_min_weight

    def test_get_expanded_terms(self):
        """Test getting all expanded terms as a set."""
        from search_kb.query_expansion import QueryExpander
        
        expander = QueryExpander()
        terms = expander.get_expanded_terms("phương trình")
        
        assert "phương trình" in terms
        # Should include synonyms like "pt"
        assert len(terms) > 1


class TestEmbeddingBatchSize:
    """Tests for embedding batch size configuration."""

    def test_default_batch_size(self):
        """Test that embedding batch size has default."""
        from search_kb.config import SearchKBConfig
        
        config = SearchKBConfig()
        assert config.embedding_batch_size == 32

    def test_custom_batch_size(self):
        """Test setting custom batch size."""
        from search_kb.config import SearchKBConfig
        
        config = SearchKBConfig(embedding_batch_size=64)
        assert config.embedding_batch_size == 64


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
