"""A small, dependency-free RAG pipeline for learning and experimentation."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SUPPORTED_SUFFIXES = {".md", ".txt"}


@dataclass(frozen=True)
class Chunk:
    """A piece of a source document with a stable citation."""

    source: str
    index: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its cosine-similarity score."""

    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    """Normalize text into simple lowercase alphanumeric terms."""
    return TOKEN_PATTERN.findall(text.casefold())


def chunk_text(
    text: str, source: str, chunk_size: int = 100, overlap: int = 20
) -> list[Chunk]:
    """Split text into word windows, retaining overlap between adjacent chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(Chunk(source, len(chunks), " ".join(window)))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_documents(directory: Path) -> list[tuple[str, str]]:
    """Load supported text files recursively, in a stable order."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Document directory does not exist: {directory}")

    documents = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            if path.suffix.casefold() == ".md":
                text = re.sub(r"(?m)^#{1,6}\s+.*(?:\n|$)", "", text)
            documents.append((path.relative_to(directory).as_posix(), text))
    return documents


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


def extractive_answer(query: str, results: list[SearchResult]) -> str:
    """Choose the most query-relevant sentence from retrieved chunks."""
    query_terms = set(tokenize(query))
    candidates = []
    for result in results:
        for sentence in re.split(r"(?<=[.!?])\s+", result.chunk.text):
            sentence = sentence.strip()
            if sentence:
                overlap = len(query_terms.intersection(tokenize(sentence)))
                candidates.append((overlap, result.score, sentence))
    if not candidates:
        return "I couldn't find a matching passage in the documents."
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


class RAGPipeline:
    """Load, chunk, retrieve, and produce a source-grounded extractive answer."""

    def __init__(self, chunks: list[Chunk]):
        self.retriever = TfidfRetriever(chunks)

    @classmethod
    def from_directory(
        cls, directory: Path, chunk_size: int = 100, overlap: int = 20
    ) -> "RAGPipeline":
        documents = load_documents(directory)
        chunks = [
            chunk
            for source, text in documents
            for chunk in chunk_text(text, source, chunk_size, overlap)
        ]
        if not chunks:
            raise ValueError(f"No .md or .txt documents found in {directory}")
        return cls(chunks)

    def ask(self, query: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        results = self.retriever.search(query, top_k)
        return extractive_answer(query, results), results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explore a local, extractive RAG pipeline (no API key needed)."
    )
    parser.add_argument(
        "--docs", type=Path, default=Path(__file__).parent / "data",
        help="Directory containing .md and .txt documents",
    )
    parser.add_argument("--question", required=True, help="Question to ask the corpus")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=100, help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=20, help="Overlapping words")
    args = parser.parse_args()

    try:
        pipeline = RAGPipeline.from_directory(args.docs, args.chunk_size, args.overlap)
        answer, results = pipeline.ask(args.question, args.top_k)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(f"Question: {args.question}\n")
    print(f"Answer: {answer}")
    if not results:
        print("\nNo relevant chunks were found.")
        return
    print("\nRetrieved context:")
    for result in results:
        print(
            f"\n[{result.chunk.source}#chunk-{result.chunk.index + 1}] "
            f"(score: {result.score:.3f})"
        )
        print(result.chunk.text)


if __name__ == "__main__":
    main()
