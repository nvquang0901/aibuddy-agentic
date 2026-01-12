"""
Topic Discovery Module

Topic modeling, concept extraction, and topic hierarchy discovery.
"""

import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any
from uuid import uuid4

import numpy as np
import structlog

from .models import (
    Concept,
    DocumentTopicAssignment,
    Topic,
    TopicHierarchy,
    TopicModelType,
)

logger = structlog.get_logger()


# ============================================================
# Text Preprocessing
# ============================================================


class TextPreprocessor:
    """Preprocesses text for topic modeling."""

    DEFAULT_STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
        "be", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "must", "shall", "can", "this",
        "that", "these", "those", "it", "its", "they", "them", "their",
        "what", "which", "who", "whom", "when", "where", "why", "how",
        "all", "each", "every", "both", "few", "more", "most", "other",
        "some", "such", "no", "not", "only", "same", "so", "than", "too",
        "very", "just", "also", "now", "here", "there", "then", "once",
    }

    def __init__(
        self,
        stopwords: set[str] | None = None,
        min_word_length: int = 2,
        lowercase: bool = True,
    ):
        self.stopwords = stopwords or self.DEFAULT_STOPWORDS
        self.min_word_length = min_word_length
        self.lowercase = lowercase

    def preprocess(self, text: str) -> list[str]:
        """Preprocess text into tokens."""
        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Remove special characters
        text = re.sub(r"[^\w\s]", " ", text)

        # Tokenize
        tokens = text.split()

        # Filter
        tokens = [
            t for t in tokens
            if len(t) >= self.min_word_length
            and t not in self.stopwords
            and not t.isdigit()
        ]

        return tokens

    def preprocess_documents(self, documents: list[str]) -> list[list[str]]:
        """Preprocess multiple documents."""
        return [self.preprocess(doc) for doc in documents]


# ============================================================
# Topic Models
# ============================================================


class TopicModel(ABC):
    """Abstract base class for topic models."""

    @abstractmethod
    def fit(self, documents: list[list[str]], num_topics: int) -> None:
        """Fit the model to documents."""
        pass

    @abstractmethod
    def get_topics(self, num_words: int = 10) -> list[Topic]:
        """Get discovered topics."""
        pass

    @abstractmethod
    def transform(self, document: list[str]) -> dict[str, float]:
        """Get topic distribution for a document."""
        pass


class SimpleLDAModel(TopicModel):
    """Simple LDA-like topic model using word co-occurrence."""

    def __init__(self, iterations: int = 100):
        self.iterations = iterations
        self.num_topics = 0
        self.vocabulary: list[str] = []
        self.word_to_idx: dict[str, int] = {}
        self.topic_word_counts: np.ndarray | None = None
        self.doc_topic_counts: np.ndarray | None = None

    def fit(self, documents: list[list[str]], num_topics: int) -> None:
        """Fit LDA model."""
        self.num_topics = num_topics

        # Build vocabulary
        word_freq = Counter(word for doc in documents for word in doc)
        self.vocabulary = [w for w, c in word_freq.most_common(5000)]
        self.word_to_idx = {w: i for i, w in enumerate(self.vocabulary)}

        num_words = len(self.vocabulary)
        num_docs = len(documents)

        # Initialize counts
        self.topic_word_counts = np.ones((num_topics, num_words))  # Smoothing
        self.doc_topic_counts = np.ones((num_docs, num_topics))  # Smoothing
        topic_counts = np.ones(num_topics) * num_words

        # Convert documents to indices
        doc_words = []
        for doc in documents:
            indices = [self.word_to_idx[w] for w in doc if w in self.word_to_idx]
            doc_words.append(indices)

        # Random topic assignments
        word_topics = []
        for d, words in enumerate(doc_words):
            topics = np.random.randint(0, num_topics, len(words))
            word_topics.append(topics)
            for w, t in zip(words, topics):
                self.topic_word_counts[t, w] += 1
                self.doc_topic_counts[d, t] += 1
                topic_counts[t] += 1

        # Gibbs sampling
        for _ in range(self.iterations):
            for d, (words, topics) in enumerate(zip(doc_words, word_topics)):
                for i, (w, old_t) in enumerate(zip(words, topics)):
                    # Remove current assignment
                    self.topic_word_counts[old_t, w] -= 1
                    self.doc_topic_counts[d, old_t] -= 1
                    topic_counts[old_t] -= 1

                    # Calculate probabilities
                    p_topic = (
                        (self.topic_word_counts[:, w] / topic_counts) *
                        self.doc_topic_counts[d, :]
                    )
                    p_topic /= p_topic.sum()

                    # Sample new topic
                    new_t = np.random.choice(num_topics, p=p_topic)
                    topics[i] = new_t

                    # Update counts
                    self.topic_word_counts[new_t, w] += 1
                    self.doc_topic_counts[d, new_t] += 1
                    topic_counts[new_t] += 1

        logger.info("lda_model_fitted", num_topics=num_topics, iterations=self.iterations)

    def get_topics(self, num_words: int = 10) -> list[Topic]:
        """Get discovered topics with top words."""
        if self.topic_word_counts is None:
            return []

        topics = []
        for t in range(self.num_topics):
            word_probs = self.topic_word_counts[t] / self.topic_word_counts[t].sum()
            top_indices = np.argsort(word_probs)[-num_words:][::-1]

            keywords = [self.vocabulary[i] for i in top_indices]
            weights = {self.vocabulary[i]: float(word_probs[i]) for i in top_indices}

            topic = Topic(
                topic_id=f"topic_{t}",
                name=f"Topic {t}: {', '.join(keywords[:3])}",
                keywords=keywords,
                keyword_weights=weights,
            )
            topics.append(topic)

        return topics

    def transform(self, document: list[str]) -> dict[str, float]:
        """Get topic distribution for a document."""
        if self.topic_word_counts is None:
            return {}

        word_indices = [self.word_to_idx[w] for w in document if w in self.word_to_idx]
        if not word_indices:
            return {f"topic_{t}": 1.0 / self.num_topics for t in range(self.num_topics)}

        topic_scores = np.zeros(self.num_topics)
        for w in word_indices:
            topic_scores += self.topic_word_counts[:, w]

        topic_scores /= topic_scores.sum()

        return {f"topic_{t}": float(topic_scores[t]) for t in range(self.num_topics)}


class NMFTopicModel(TopicModel):
    """Non-negative Matrix Factorization topic model."""

    def __init__(self, max_iter: int = 200):
        self.max_iter = max_iter
        self.num_topics = 0
        self.vocabulary: list[str] = []
        self.word_to_idx: dict[str, int] = {}
        self.W: np.ndarray | None = None  # Document-topic matrix
        self.H: np.ndarray | None = None  # Topic-word matrix

    def fit(self, documents: list[list[str]], num_topics: int) -> None:
        """Fit NMF model."""
        self.num_topics = num_topics

        # Build vocabulary and TF-IDF matrix
        word_freq = Counter(word for doc in documents for word in doc)
        self.vocabulary = [w for w, _ in word_freq.most_common(5000)]
        self.word_to_idx = {w: i for i, w in enumerate(self.vocabulary)}

        num_docs = len(documents)
        num_words = len(self.vocabulary)

        # Build term-frequency matrix
        V = np.zeros((num_docs, num_words))
        for d, doc in enumerate(documents):
            for word in doc:
                if word in self.word_to_idx:
                    V[d, self.word_to_idx[word]] += 1

        # Apply TF-IDF
        df = (V > 0).sum(axis=0)
        idf = np.log((num_docs + 1) / (df + 1)) + 1
        V = V * idf

        # NMF decomposition
        self.W = np.random.rand(num_docs, num_topics)
        self.H = np.random.rand(num_topics, num_words)

        for _ in range(self.max_iter):
            # Update H
            self.H *= (self.W.T @ V) / (self.W.T @ self.W @ self.H + 1e-10)
            # Update W
            self.W *= (V @ self.H.T) / (self.W @ self.H @ self.H.T + 1e-10)

        logger.info("nmf_model_fitted", num_topics=num_topics)

    def get_topics(self, num_words: int = 10) -> list[Topic]:
        """Get discovered topics."""
        if self.H is None:
            return []

        topics = []
        for t in range(self.num_topics):
            top_indices = np.argsort(self.H[t])[-num_words:][::-1]
            keywords = [self.vocabulary[i] for i in top_indices]
            weights = {self.vocabulary[i]: float(self.H[t, i]) for i in top_indices}

            topic = Topic(
                topic_id=f"topic_{t}",
                name=f"Topic {t}: {', '.join(keywords[:3])}",
                keywords=keywords,
                keyword_weights=weights,
            )
            topics.append(topic)

        return topics

    def transform(self, document: list[str]) -> dict[str, float]:
        """Get topic distribution for a document."""
        if self.H is None:
            return {}

        vec = np.zeros(len(self.vocabulary))
        for word in document:
            if word in self.word_to_idx:
                vec[self.word_to_idx[word]] += 1

        if vec.sum() == 0:
            return {f"topic_{t}": 1.0 / self.num_topics for t in range(self.num_topics)}

        # Solve for topic weights
        topic_weights = np.linalg.lstsq(self.H.T, vec, rcond=None)[0]
        topic_weights = np.maximum(topic_weights, 0)
        topic_weights /= topic_weights.sum() + 1e-10

        return {f"topic_{t}": float(topic_weights[t]) for t in range(self.num_topics)}


# ============================================================
# Concept Extractor
# ============================================================


class ConceptExtractor:
    """Extracts concepts from text."""

    def __init__(
        self,
        preprocessor: TextPreprocessor | None = None,
        min_frequency: int = 2,
        max_concepts: int = 100,
    ):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.min_frequency = min_frequency
        self.max_concepts = max_concepts

    def extract(
        self,
        documents: list[str],
        document_ids: list[str] | None = None,
    ) -> list[Concept]:
        """Extract concepts from documents."""
        document_ids = document_ids or [str(i) for i in range(len(documents))]

        # Preprocess
        tokenized = self.preprocessor.preprocess_documents(documents)

        # Count word frequencies
        word_freq = Counter()
        word_docs: dict[str, set[str]] = defaultdict(set)

        for doc_id, tokens in zip(document_ids, tokenized):
            for token in tokens:
                word_freq[token] += 1
                word_docs[token].add(doc_id)

        # Extract bigrams
        bigram_freq = Counter()
        for tokens in tokenized:
            for i in range(len(tokens) - 1):
                bigram = f"{tokens[i]} {tokens[i + 1]}"
                bigram_freq[bigram] += 1

        # Create concepts
        concepts = []

        # Single word concepts
        for word, freq in word_freq.most_common(self.max_concepts):
            if freq < self.min_frequency:
                break

            # Calculate importance (TF-IDF like)
            df = len(word_docs[word])
            idf = np.log(len(documents) / (df + 1)) + 1
            importance = freq * idf / len(documents)

            concept = Concept(
                concept_id=str(uuid4()),
                name=word,
                frequency=freq,
                importance_score=float(importance),
                source_documents=list(word_docs[word]),
            )
            concepts.append(concept)

        # Bigram concepts
        for bigram, freq in bigram_freq.most_common(self.max_concepts // 2):
            if freq < self.min_frequency:
                break

            concept = Concept(
                concept_id=str(uuid4()),
                name=bigram,
                frequency=freq,
                importance_score=float(freq / len(documents)),
            )
            concepts.append(concept)

        # Sort by importance
        concepts.sort(key=lambda c: c.importance_score, reverse=True)

        logger.info("concepts_extracted", count=len(concepts))
        return concepts[:self.max_concepts]

    def extract_noun_phrases(self, text: str) -> list[str]:
        """Extract noun phrases using simple patterns."""
        # Simple pattern: adjective* noun+
        # This is a basic implementation; use spaCy for better results
        words = text.lower().split()
        phrases = []

        i = 0
        while i < len(words):
            phrase = []
            # Collect potential noun phrase
            while i < len(words) and len(words[i]) > 2:
                phrase.append(words[i])
                i += 1
                if len(phrase) >= 4:
                    break

            if len(phrase) >= 2:
                phrases.append(" ".join(phrase))

            i += 1

        return phrases


# ============================================================
# Topic Hierarchy Builder
# ============================================================


class TopicHierarchyBuilder:
    """Builds hierarchical topic structure."""

    def __init__(self, similarity_threshold: float = 0.3):
        self.similarity_threshold = similarity_threshold

    def build(self, topics: list[Topic]) -> TopicHierarchy:
        """Build topic hierarchy based on keyword overlap."""
        if not topics:
            return TopicHierarchy()

        # Calculate topic similarities
        similarities = self._calculate_similarities(topics)

        # Build hierarchy using agglomerative approach
        topic_tree: dict[str, list[str]] = defaultdict(list)
        root_topics: list[str] = []
        assigned = set()

        # Sort by number of keywords (broader topics first)
        sorted_topics = sorted(topics, key=lambda t: len(t.keywords), reverse=True)

        for topic in sorted_topics:
            if topic.topic_id in assigned:
                continue

            # Find if this topic should be child of another
            best_parent = None
            best_sim = 0

            for other in sorted_topics:
                if other.topic_id == topic.topic_id:
                    continue
                if other.topic_id in assigned:
                    continue

                sim = similarities.get((other.topic_id, topic.topic_id), 0)
                if sim > best_sim and sim > self.similarity_threshold:
                    # Check if other is broader (more keywords overlap with others)
                    if len(other.keywords) >= len(topic.keywords):
                        best_sim = sim
                        best_parent = other.topic_id

            if best_parent:
                topic_tree[best_parent].append(topic.topic_id)
                topic.parent_topic_id = best_parent
            else:
                root_topics.append(topic.topic_id)

            assigned.add(topic.topic_id)

        # Calculate depth
        max_depth = self._calculate_depth(topic_tree, root_topics)

        return TopicHierarchy(
            root_topics=root_topics,
            topic_tree=dict(topic_tree),
            depth=max_depth,
            total_topics=len(topics),
        )

    def _calculate_similarities(
        self,
        topics: list[Topic],
    ) -> dict[tuple[str, str], float]:
        """Calculate pairwise topic similarities."""
        similarities = {}

        for i, t1 in enumerate(topics):
            for t2 in topics[i + 1:]:
                # Jaccard similarity of keywords
                set1 = set(t1.keywords)
                set2 = set(t2.keywords)

                if not set1 or not set2:
                    continue

                intersection = len(set1 & set2)
                union = len(set1 | set2)
                sim = intersection / union if union > 0 else 0

                similarities[(t1.topic_id, t2.topic_id)] = sim
                similarities[(t2.topic_id, t1.topic_id)] = sim

        return similarities

    def _calculate_depth(
        self,
        tree: dict[str, list[str]],
        roots: list[str],
    ) -> int:
        """Calculate maximum depth of hierarchy."""
        if not roots:
            return 0

        max_depth = 0

        def dfs(node: str, depth: int):
            nonlocal max_depth
            max_depth = max(max_depth, depth)
            for child in tree.get(node, []):
                dfs(child, depth + 1)

        for root in roots:
            dfs(root, 1)

        return max_depth


# ============================================================
# Topic Discovery Engine
# ============================================================


class TopicDiscoveryEngine:
    """Main engine for topic discovery."""

    def __init__(
        self,
        model_type: TopicModelType = TopicModelType.NMF,
        preprocessor: TextPreprocessor | None = None,
    ):
        self.model_type = model_type
        self.preprocessor = preprocessor or TextPreprocessor()
        self.model: TopicModel | None = None
        self.topics: list[Topic] = []
        self.hierarchy: TopicHierarchy | None = None
        self.concept_extractor = ConceptExtractor(self.preprocessor)
        self.hierarchy_builder = TopicHierarchyBuilder()

    def discover_topics(
        self,
        documents: list[str],
        num_topics: int = 10,
        num_words: int = 10,
    ) -> list[Topic]:
        """Discover topics from documents."""
        # Preprocess
        tokenized = self.preprocessor.preprocess_documents(documents)

        # Create model
        if self.model_type == TopicModelType.LDA:
            self.model = SimpleLDAModel()
        else:
            self.model = NMFTopicModel()

        # Fit and get topics
        self.model.fit(tokenized, num_topics)
        self.topics = self.model.get_topics(num_words)

        # Calculate document counts
        for topic in self.topics:
            count = 0
            for doc in tokenized:
                dist = self.model.transform(doc)
                if dist.get(topic.topic_id, 0) > 0.2:
                    count += 1
            topic.document_count = count

        logger.info("topics_discovered", count=len(self.topics))
        return self.topics

    def build_hierarchy(self) -> TopicHierarchy:
        """Build topic hierarchy."""
        self.hierarchy = self.hierarchy_builder.build(self.topics)
        return self.hierarchy

    def extract_concepts(
        self,
        documents: list[str],
        max_concepts: int = 100,
    ) -> list[Concept]:
        """Extract concepts from documents."""
        return self.concept_extractor.extract(documents)

    def assign_topics(
        self,
        document: str,
        document_id: str | None = None,
    ) -> DocumentTopicAssignment:
        """Assign topics to a document."""
        if self.model is None:
            raise ValueError("Model not fitted. Call discover_topics first.")

        document_id = document_id or str(uuid4())
        tokens = self.preprocessor.preprocess(document)
        distribution = self.model.transform(tokens)

        # Find dominant topic
        dominant_topic = max(distribution.items(), key=lambda x: x[1])[0] if distribution else None
        confidence = distribution.get(dominant_topic, 0) if dominant_topic else 0

        return DocumentTopicAssignment(
            document_id=document_id,
            topic_distribution=distribution,
            dominant_topic_id=dominant_topic,
            confidence=confidence,
        )

    def get_similar_topics(
        self,
        topic_id: str,
        top_k: int = 5,
    ) -> list[tuple[Topic, float]]:
        """Get similar topics based on keyword overlap."""
        target = None
        for topic in self.topics:
            if topic.topic_id == topic_id:
                target = topic
                break

        if not target:
            return []

        similarities = []
        target_keywords = set(target.keywords)

        for topic in self.topics:
            if topic.topic_id == topic_id:
                continue

            topic_keywords = set(topic.keywords)
            intersection = len(target_keywords & topic_keywords)
            union = len(target_keywords | topic_keywords)
            similarity = intersection / union if union > 0 else 0

            similarities.append((topic, similarity))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def get_topic_evolution(
        self,
        documents: list[str],
        timestamps: list[datetime],
        num_windows: int = 5,
    ) -> list[dict[str, Any]]:
        """Track topic evolution over time."""
        if not documents or not timestamps:
            return []

        # Sort by timestamp
        sorted_data = sorted(zip(timestamps, documents), key=lambda x: x[0])
        timestamps, documents = zip(*sorted_data)

        # Split into windows
        window_size = len(documents) // num_windows
        evolution = []

        for i in range(num_windows):
            start_idx = i * window_size
            end_idx = start_idx + window_size if i < num_windows - 1 else len(documents)

            window_docs = list(documents[start_idx:end_idx])
            window_start = timestamps[start_idx]
            window_end = timestamps[end_idx - 1]

            # Get topic distribution for window
            topic_counts = defaultdict(int)
            for doc in window_docs:
                assignment = self.assign_topics(doc)
                if assignment.dominant_topic_id:
                    topic_counts[assignment.dominant_topic_id] += 1

            evolution.append({
                "window": i,
                "start": window_start,
                "end": window_end,
                "document_count": len(window_docs),
                "topic_distribution": dict(topic_counts),
            })

        return evolution


# ============================================================
# Global Instance & Convenience Functions
# ============================================================


_default_engine: TopicDiscoveryEngine | None = None


def get_topic_discovery_engine() -> TopicDiscoveryEngine:
    """Get the default topic discovery engine."""
    global _default_engine
    if _default_engine is None:
        _default_engine = TopicDiscoveryEngine()
    return _default_engine


def discover_topics(
    documents: list[str],
    num_topics: int = 10,
) -> list[Topic]:
    """Discover topics from documents."""
    return get_topic_discovery_engine().discover_topics(documents, num_topics)


def extract_concepts(
    documents: list[str],
    max_concepts: int = 100,
) -> list[Concept]:
    """Extract concepts from documents."""
    return get_topic_discovery_engine().extract_concepts(documents, max_concepts)
