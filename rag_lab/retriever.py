"""Retrieval implementation."""

import math
from collections import Counter

from rag_lab.models import Chunk, SearchResult
from rag_lab.text_utils import tokenize


class TfidfRetriever:
    """A minimal TF-IDF vector-space retriever using cosine similarity."""

    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Cannot build a retriever without document chunks")
        self.chunks = chunks
        self.document_frequencies: Counter[str] = Counter()
        self.term_counts: list[Counter[str]] = []
        for chunk in chunks:
            counts = Counter(tokenize(chunk.text))
            self.term_counts.append(counts)
            self.document_frequencies.update(counts.keys())
        self.document_count = len(chunks)

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        vector = {}
        for term, count in counts.items():
            frequency = self.document_frequencies.get(term, 0)
            inverse_document_frequency = math.log(
                (1 + self.document_count) / (1 + frequency)
            ) + 1
            vector[term] = count * inverse_document_frequency
        return vector

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """Return the highest-scoring chunks for a non-empty query."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query_terms = Counter(tokenize(query))
        if not query_terms:
            raise ValueError("Query must contain at least one letter or number")

        query_vector = self._vector(query_terms)
        query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
        results = []
        for chunk, term_counts in zip(self.chunks, self.term_counts):
            document_vector = self._vector(term_counts)
            document_norm = math.sqrt(
                sum(value * value for value in document_vector.values())
            )
            dot_product = sum(
                weight * document_vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            score = dot_product / (query_norm * document_norm) if document_norm else 0.0
            if score > 0:
                results.append(SearchResult(chunk, score))
        results.sort(key=lambda result: result.score, reverse=True)
        return results[:top_k]
