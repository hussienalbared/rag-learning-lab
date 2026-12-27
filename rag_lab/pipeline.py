"""Coordinates the document, retrieval, and answer stages."""

from pathlib import Path

from rag_lab.generators import AnswerGenerator, ExtractiveAnswerGenerator
from rag_lab.models import Chunk, SearchResult
from rag_lab.retriever import LangChainBm25Retriever
from rag_lab.text_utils import DocumentLoader, chunk_text


class RAGPipeline:
    """Load, chunk, retrieve, and generate an answer."""

    def __init__(
        self,
        chunks: list[Chunk],
        generator: AnswerGenerator | None = None,
    ):
        self.retriever = LangChainBm25Retriever(chunks)
        self.generator = generator or ExtractiveAnswerGenerator()

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        chunk_size: int = 100,
        overlap: int = 20,
        generator: AnswerGenerator | None = None,
    ) -> "RAGPipeline":
        documents = DocumentLoader(directory).load()
        chunks = [
            chunk
            for source, text in documents
            for chunk in chunk_text(text, source, chunk_size, overlap)
        ]
        if not chunks:
            raise ValueError(f"No .md or .txt documents found in {directory}")
        return cls(chunks, generator)

    def ask(self, query: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        results = self.retriever.search(query, top_k)
        if not results:
            return (
                "I couldn't find a matching passage in the documents.",
                results,
            )
        return self.generator.generate(query, results), results
