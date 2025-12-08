"""
Semantic Chunker - Algorithm 1 Implementation (Paper Compliant)
SemRAG Architecture

Implements semantic chunking based on cosine distance between consecutive
sentence embeddings with threshold-based break/merge logic.

PAPER COMPLIANCE:
- Algorithm 1, Line 3: S^ = BufferMerge(S, b) - Uses buffered sentences for embeddings
"""

import re
from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm


class SemanticChunker:
    """
    Semantic chunking using cosine distance between sentence embeddings.
    
    Algorithm 1 (Paper Compliant):
    1. Split text into sentences
    2. Buffer sentences (merge with neighbors for context) 
    3. Embed BUFFERED sentences using sentence-transformers
    4. Calculate cosine distance d = 1 - cos_sim(s_i, s_{i+1})
    5. If d < threshold: MERGE sentences into current chunk
       If d >= threshold: BREAK and start new chunk
    6. Enforce max token limit, split oversized chunks into sub-chunks
    """
    
    def __init__(
        self,
        threshold: float = 0.6,
        max_tokens: int = 1024,
        sub_chunk_size: int = 128,
        overlap: int = 32,
        min_chunk_chars: int = 500,
        buffer_size: int = 1,  # NEW: Buffer size for sentence context
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Initialize the semantic chunker.
        
        Args:
            threshold (τ): Cosine distance threshold for breaking chunks.
                          Higher = requires bigger topic shift to split (larger chunks).
            max_tokens: Maximum tokens per chunk (hard limit).
            sub_chunk_size: Token size for splitting oversized chunks.
            overlap: Token overlap between sub-chunks.
            min_chunk_chars: Minimum characters in a chunk before allowing a split.
            buffer_size: Number of neighbor sentences to include in buffer (Algorithm 1).
                        0 = no buffering, 1 = prev+current+next, 2 = prev2+prev+current+next+next2
            model_name: Sentence transformer model for embeddings.
        """
        self.threshold = threshold
        self.max_tokens = max_tokens
        self.sub_chunk_size = sub_chunk_size
        self.overlap = overlap
        self.min_chunk_chars = min_chunk_chars
        self.buffer_size = buffer_size
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using regex pattern.
        Handles common abbreviations and edge cases.
        """
        # Clean the text
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Simple sentence splitting on ., !, ? followed by space and capital letter
        parts = re.split(r'([.!?])\s+(?=[A-Z])', text)
        
        sentences = []
        i = 0
        while i < len(parts):
            if i + 1 < len(parts) and parts[i + 1] in '.!?':
                sentences.append(parts[i] + parts[i + 1])
                i += 2
            else:
                if parts[i].strip():
                    sentences.append(parts[i])
                i += 1
        
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    
    def _buffer_sentences(self, sentences: List[str], buffer_size: int = 1) -> List[str]:
        """
        Create buffered sentences by merging with neighbors.
        
        Algorithm 1, Line 3: S^ = BufferMerge(S, b)
        
        For each sentence s_i, create buffered version:
        buffered[i] = sentences[i-buffer_size:i+buffer_size+1] joined
        
        This captures local context for better semantic embedding.
        
        Args:
            sentences: List of original sentences.
            buffer_size: Number of neighbors on each side to include.
                        0 = no buffering (just the sentence itself)
                        1 = prev + current + next
                        2 = prev2 + prev + current + next + next2
        
        Returns:
            List of buffered sentences (same length as input).
        """
        if buffer_size == 0:
            return sentences.copy()
        
        buffered = []
        n = len(sentences)
        
        for i in range(n):
            # Get range of indices to include
            start_idx = max(0, i - buffer_size)
            end_idx = min(n, i + buffer_size + 1)
            
            # Merge sentences in buffer window
            buffer_text = ' '.join(sentences[start_idx:end_idx])
            buffered.append(buffer_text)
        
        return buffered
    
    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count. Rough approximation: ~4 chars per token.
        """
        return len(text) // 4
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _cosine_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine distance: d = 1 - cosine_similarity."""
        return 1.0 - self._cosine_similarity(vec1, vec2)
    
    def _split_oversized_chunk(self, text: str) -> List[str]:
        """
        Split an oversized chunk into sub-chunks with overlap.
        """
        words = text.split()
        sub_chunks = []
        
        words_per_chunk = int(self.sub_chunk_size * 0.75)
        overlap_words = int(self.overlap * 0.75)
        
        if words_per_chunk <= 0:
            words_per_chunk = 50
        if overlap_words >= words_per_chunk:
            overlap_words = words_per_chunk // 4
        
        start = 0
        while start < len(words):
            end = min(start + words_per_chunk, len(words))
            sub_chunk = ' '.join(words[start:end])
            sub_chunks.append(sub_chunk)
            
            start = end - overlap_words
            if start >= len(words) or end == len(words):
                break
        
        return sub_chunks
    
    def chunk(self, text: str, buffer_size: int = None) -> List[str]:
        """
        Perform semantic chunking on the input text.
        
        Algorithm 1 (Paper Compliant):
        1. Split into sentences S
        2. Create buffered sentences S^ = BufferMerge(S, buffer_size)
        3. Embed BUFFERED sentences (captures context)
        4. Calculate distances between consecutive embeddings
        5. Split/merge based on threshold and minimum chunk size
        
        Args:
            text: Input text to chunk.
            buffer_size: Override default buffer size (None = use self.buffer_size)
            
        Returns:
            List of semantically coherent text chunks.
        """
        # Use provided buffer_size or default
        buf_size = buffer_size if buffer_size is not None else self.buffer_size
        
        # Step 1: Split into sentences
        sentences = self._split_into_sentences(text)
        
        if not sentences:
            return []
        
        if len(sentences) == 1:
            if self._estimate_tokens(sentences[0]) > self.max_tokens:
                return self._split_oversized_chunk(sentences[0])
            return sentences
        
        # Step 2: Create BUFFERED sentences (Algorithm 1, Line 3)
        buffered_sentences = self._buffer_sentences(sentences, buf_size)
        
        embeddings = self.model.encode(
            buffered_sentences,
            convert_to_numpy=True,
            show_progress_bar=len(sentences) > 50,
            batch_size=64
        )
        
        # Step 4 & 5: Calculate distances and create chunks
        # NOTE: We use ORIGINAL sentences for chunk text, but BUFFERED embeddings for distance
        chunks = []
        current_chunk_sentences = [sentences[0]]
        
        for i in range(len(sentences) - 1):
            # Calculate cosine distance between consecutive BUFFERED embeddings
            distance = self._cosine_distance(embeddings[i], embeddings[i + 1])
            
            # Get current chunk size
            current_chunk_text = ' '.join(current_chunk_sentences)
            current_chunk_size = len(current_chunk_text)
            
            # Only consider splitting if chunk meets minimum size requirement
            should_split = (
                distance >= self.threshold and 
                current_chunk_size >= self.min_chunk_chars
            )
            
            if should_split:
                # BREAK: semantic shift detected AND chunk is large enough
                chunks.append(current_chunk_text)
                current_chunk_sentences = [sentences[i + 1]]
            else:
                # MERGE: either semantically similar OR chunk too small
                current_chunk_sentences.append(sentences[i + 1])
        
        # Add the last chunk
        if current_chunk_sentences:
            chunk_text = ' '.join(current_chunk_sentences)
            chunks.append(chunk_text)
        
        # Step 6: Enforce max token limit
        final_chunks = []
        for chunk in chunks:
            if self._estimate_tokens(chunk) > self.max_tokens:
                sub_chunks = self._split_oversized_chunk(chunk)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
        
        return final_chunks
    
    def chunk_with_metadata(self, text: str) -> List[dict]:
        """
        Chunk text and return with metadata including embeddings.
        """
        chunks = self.chunk(text)
        
        if not chunks:
            return []
        
        chunk_embeddings = self.model.encode(chunks, convert_to_numpy=True)
        
        result = []
        for i, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
            result.append({
                'text': chunk,
                'embedding': embedding.tolist(),
                'index': i,
                'token_estimate': self._estimate_tokens(chunk)
            })
        
        return result
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text string."""
        return self.model.encode(text, convert_to_numpy=True)
