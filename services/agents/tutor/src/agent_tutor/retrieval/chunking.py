"""Text chunking utilities with Vietnamese language support."""

import re
import logging
from typing import List, Dict, Any, Optional

from agent_tutor.retrieval.models import DocumentChunk

logger = logging.getLogger(__name__)

# Try to import pyvi for Vietnamese word segmentation
try:
    from pyvi import ViTokenizer
    PYVI_AVAILABLE = True
except ImportError:
    PYVI_AVAILABLE = False
    logger.info("pyvi not available, using basic Vietnamese chunking")


class VietnameseTextChunker:
    """Advanced text chunker with Vietnamese language support.

    Features:
    - Vietnamese sentence detection with proper punctuation handling
    - Optional word segmentation using pyvi
    - Character-based overlap for context preservation
    - Semantic boundary detection (paragraphs, headers)
    """

    # Vietnamese-specific sentence ending patterns
    VIETNAMESE_SENTENCE_ENDINGS = re.compile(
        r'(?<=[.!?…])'  # Standard endings
        r'(?:\s+|$)'    # Followed by whitespace or end
        r'|'
        r'(?<=[.!?])["\'\)\]»]'  # Endings with closing quotes/brackets
        r'(?:\s+|$)'
    )

    # Paragraph boundaries
    PARAGRAPH_PATTERN = re.compile(r'\n\s*\n')

    # Header patterns (for educational content)
    HEADER_PATTERN = re.compile(
        r'^(?:'
        r'(?:Bài|Chương|Phần|Mục|Tiết)\s+\d+[.:]\s*'  # Vietnamese headers
        r'|'
        r'(?:\d+\.)+\s+'  # Numbered sections like "1.2.3 "
        r'|'
        r'[A-Z][A-Z\s]+:'  # ALL CAPS headers
        r')',
        re.MULTILINE
    )

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        use_word_segmentation: bool = False,
        respect_paragraphs: bool = True
    ):
        """Initialize Vietnamese text chunker.

        Args:
            chunk_size: Maximum chunk size in characters
            overlap: Character overlap between chunks for context
            use_word_segmentation: Use pyvi for Vietnamese word segmentation
            respect_paragraphs: Try to keep paragraphs together when possible
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.use_word_segmentation = use_word_segmentation and PYVI_AVAILABLE
        self.respect_paragraphs = respect_paragraphs

    def chunk_text(
        self,
        text: str,
        doc_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Chunk text into smaller pieces with Vietnamese support.

        Args:
            text: Text to chunk
            doc_id: Document identifier
            metadata: Additional metadata

        Returns:
            List of document chunks
        """
        if not text or not text.strip():
            return []

        metadata = metadata or {}
        chunks = []

        # Normalize text
        text = self._normalize_text(text)

        # Split into semantic units (paragraphs or sentences)
        if self.respect_paragraphs:
            units = self._split_into_paragraphs(text)
        else:
            units = self._split_vietnamese_sentences(text)

        current_chunk = ""
        chunk_idx = 0

        for unit in units:
            unit = unit.strip()
            if not unit:
                continue

            # Check if adding this unit exceeds chunk size
            if len(current_chunk) + len(unit) + 1 <= self.chunk_size:
                current_chunk += unit + " "
            else:
                # Save current chunk if not empty
                if current_chunk.strip():
                    chunks.append(self._create_chunk(
                        doc_id, chunk_idx, current_chunk.strip(), metadata
                    ))
                    chunk_idx += 1

                    # Calculate overlap from end of current chunk
                    overlap_text = self._get_overlap_text(current_chunk)
                    current_chunk = overlap_text

                # Handle unit larger than chunk_size
                if len(unit) > self.chunk_size:
                    # Split large unit into smaller pieces
                    sub_chunks = self._split_large_unit(unit)
                    for i, sub_chunk in enumerate(sub_chunks[:-1]):
                        chunks.append(self._create_chunk(
                            doc_id, chunk_idx, sub_chunk.strip(), metadata
                        ))
                        chunk_idx += 1
                    # Keep last sub_chunk for continuation
                    current_chunk += sub_chunks[-1] + " " if sub_chunks else ""
                else:
                    current_chunk += unit + " "

        # Add final chunk
        if current_chunk.strip():
            chunks.append(self._create_chunk(
                doc_id, chunk_idx, current_chunk.strip(), metadata
            ))

        logger.debug(f"Chunked document {doc_id} into {len(chunks)} chunks")
        return chunks

    def _normalize_text(self, text: str) -> str:
        """Normalize Vietnamese text.

        Args:
            text: Raw text

        Returns:
            Normalized text
        """
        # Normalize whitespace
        text = re.sub(r'[ \t]+', ' ', text)
        # Normalize newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Remove zero-width characters
        text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
        return text.strip()

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs, then sentences if needed.

        Args:
            text: Text to split

        Returns:
            List of text units (paragraphs or sentences)
        """
        paragraphs = self.PARAGRAPH_PATTERN.split(text)
        units = []

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If paragraph is too large, split into sentences
            if len(para) > self.chunk_size:
                sentences = self._split_vietnamese_sentences(para)
                units.extend(sentences)
            else:
                units.append(para)

        return units

    def _split_vietnamese_sentences(self, text: str) -> List[str]:
        """Split Vietnamese text into sentences.

        Handles:
        - Standard punctuation (.!?)
        - Vietnamese ellipsis (…)
        - Quoted sentences
        - Abbreviations (common Vietnamese patterns)

        Args:
            text: Text to split

        Returns:
            List of sentences
        """
        # Protect common abbreviations
        protected_text = text
        abbreviations = [
            (r'(?i)\bPGS\.', 'PGS_DOT_'),
            (r'(?i)\bTS\.', 'TS_DOT_'),
            (r'(?i)\bThS\.', 'ThS_DOT_'),
            (r'(?i)\bGS\.', 'GS_DOT_'),
            (r'(?i)\bTr\.', 'Tr_DOT_'),
            (r'(?i)\bSố\.', 'So_DOT_'),
            (r'(?i)\bv\.v\.', 'v_v_DOT_'),
            (r'(?i)\betc\.', 'etc_DOT_'),
        ]

        for pattern, replacement in abbreviations:
            protected_text = re.sub(pattern, replacement, protected_text)

        # Split by sentence endings
        # This pattern handles Vietnamese sentence boundaries better
        sentence_pattern = re.compile(
            r'(?<=[.!?…])'  # After sentence-ending punctuation
            r'(?:'
            r'["\'\)\]»]?'  # Optional closing quote/bracket
            r'\s+'          # Required whitespace
            r'(?=[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ\d])'  # Followed by capital or number
            r'|'
            r'\s*$'  # Or end of string
            r')'
        )

        sentences = sentence_pattern.split(protected_text)

        # Restore abbreviations
        result = []
        for s in sentences:
            s = s.strip()
            if s:
                for pattern, replacement in abbreviations:
                    s = s.replace(replacement, pattern.replace(r'(?i)\b', '').replace('\\', ''))
                # Fix the replacement properly
                s = s.replace('PGS_DOT_', 'PGS.')
                s = s.replace('TS_DOT_', 'TS.')
                s = s.replace('ThS_DOT_', 'ThS.')
                s = s.replace('GS_DOT_', 'GS.')
                s = s.replace('Tr_DOT_', 'Tr.')
                s = s.replace('So_DOT_', 'Số.')
                s = s.replace('v_v_DOT_', 'v.v.')
                s = s.replace('etc_DOT_', 'etc.')
                result.append(s)

        return result if result else [text]

    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from end of chunk.

        Uses character-based overlap for consistency.

        Args:
            text: Current chunk text

        Returns:
            Overlap text to prepend to next chunk
        """
        if self.overlap <= 0 or len(text) <= self.overlap:
            return ""

        # Get last N characters
        overlap_text = text[-self.overlap:]

        # Try to start at a word boundary
        space_idx = overlap_text.find(' ')
        if space_idx > 0 and space_idx < len(overlap_text) // 2:
            overlap_text = overlap_text[space_idx + 1:]

        return overlap_text + " "

    def _split_large_unit(self, text: str) -> List[str]:
        """Split a large text unit that exceeds chunk_size.

        Args:
            text: Large text to split

        Returns:
            List of smaller text pieces
        """
        pieces = []
        remaining = text

        while len(remaining) > self.chunk_size:
            # Find a good break point near chunk_size
            break_point = self._find_break_point(remaining, self.chunk_size)
            pieces.append(remaining[:break_point])
            remaining = remaining[break_point:].strip()

        if remaining:
            pieces.append(remaining)

        return pieces

    def _find_break_point(self, text: str, max_pos: int) -> int:
        """Find a good break point in text near max_pos.

        Prefers breaking at: sentence end > comma > word boundary

        Args:
            text: Text to break
            max_pos: Maximum position for break

        Returns:
            Position to break at
        """
        if len(text) <= max_pos:
            return len(text)

        search_text = text[:max_pos]

        # Try to find sentence end
        for punct in ['. ', '! ', '? ', '… ']:
            idx = search_text.rfind(punct)
            if idx > max_pos * 0.5:  # At least halfway through
                return idx + len(punct)

        # Try comma
        comma_idx = search_text.rfind(', ')
        if comma_idx > max_pos * 0.6:
            return comma_idx + 2

        # Try word boundary
        space_idx = search_text.rfind(' ')
        if space_idx > max_pos * 0.7:
            return space_idx + 1

        # Hard break at max_pos
        return max_pos

    def _create_chunk(
        self,
        doc_id: str,
        chunk_idx: int,
        content: str,
        metadata: Dict[str, Any]
    ) -> DocumentChunk:
        """Create a DocumentChunk with metadata.

        Args:
            doc_id: Document ID
            chunk_idx: Chunk index
            content: Chunk content
            metadata: Base metadata

        Returns:
            DocumentChunk instance
        """
        return DocumentChunk(
            id=f"{doc_id}_{chunk_idx}",
            content=content,
            metadata={
                **metadata,
                "chunk_idx": chunk_idx,
                "chunk_length": len(content),
            },
        )

    def segment_words(self, text: str) -> str:
        """Segment Vietnamese text into words using pyvi.

        Args:
            text: Text to segment

        Returns:
            Segmented text with word boundaries marked
        """
        if not self.use_word_segmentation or not PYVI_AVAILABLE:
            return text

        try:
            return ViTokenizer.tokenize(text)
        except Exception as e:
            logger.warning(f"Word segmentation failed: {e}")
            return text


# Backward compatible alias
class TextChunker(VietnameseTextChunker):
    """Backward compatible alias for VietnameseTextChunker."""
    pass


def chunk_tool_document(
    tool_name: str,
    description: str,
    examples: List[str] = None,
    chunk_size: int = 500,
) -> List[DocumentChunk]:
    """Chunk tool document for indexing.

    Args:
        tool_name: Tool name
        description: Tool description
        examples: Example usages
        chunk_size: Chunk size

    Returns:
        List of document chunks
    """
    chunker = TextChunker(chunk_size)

    # Create combined text
    text = f"Tool: {tool_name}\n\nDescription: {description}"
    if examples:
        text += "\n\nExamples:\n" + "\n".join(f"- {e}" for e in examples)

    return chunker.chunk_text(
        text,
        doc_id=tool_name,
        metadata={"tool_name": tool_name},
    )
