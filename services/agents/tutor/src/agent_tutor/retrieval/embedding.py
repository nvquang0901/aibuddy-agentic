"""Embedding utilities."""

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available")


class EmbeddingModel:
    """Embedding model wrapper."""

    def __init__(
        self,
        model_name: str = "AITeamVN/Vietnamese_Embedding",
        dimension: int = 768,
        model_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        use_gpu: bool = False,
    ):
        """Initialize embedding model.

        Args:
            model_name: Model name (default: AITeamVN/Vietnamese_Embedding)
            dimension: Embedding dimension (default: 768)
            model_path: Optional local path to model
            cache_dir: Optional cache directory for model
            use_gpu: Whether to use GPU for inference
        """
        self.model_name = model_name
        self.dimension = dimension
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.use_gpu = use_gpu
        self._model = None

        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                # Use local path if available, otherwise use model name
                load_path = model_path if model_path else model_name
                device = "cuda" if use_gpu else "cpu"

                self._model = SentenceTransformer(
                    load_path,
                    device=device,
                    cache_folder=cache_dir,
                )
                logger.info(f"Loaded embedding model: {load_path} (dim={dimension}, device={device})")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")

    def embed(self, text: str) -> List[float]:
        """Embed single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        if not text:
            return [0.0] * self.dimension

        if self._model:
            embedding = self._model.encode(text, convert_to_numpy=True)
            return embedding.tolist()

        # Fallback: simple hash-based embedding
        return self._simple_embed(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts.

        Args:
            texts: Texts to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        if self._model:
            embeddings = self._model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()

        # Fallback
        return [self._simple_embed(t) for t in texts]

    def _simple_embed(self, text: str) -> List[float]:
        """Simple hash-based embedding fallback.

        Args:
            text: Text to embed

        Returns:
            Pseudo-embedding vector
        """
        # Use hash to generate deterministic pseudo-embedding
        np.random.seed(hash(text) % (2**32))
        return np.random.randn(self.dimension).tolist()

    def similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Similarity score (0-1)
        """
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
