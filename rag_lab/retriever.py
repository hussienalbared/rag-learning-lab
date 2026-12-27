"""Retrieval implementation."""

from langchain_community.retrievers import BM25Retriever

from langchain_core.documents import Document
from rag_lab.models import Chunk, SearchResult
from rag_lab.text_utils import tokenize


class LangChainBm25Retriever:
    """LangChain-backed BM25 retriever for a small, local corpus."""

    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Cannot build a retriever without document chunks")
        self.chunks = chunks
        documents = [
            Document(
                page_content=chunk.text,
                metadata={"source": chunk.source, "chunk_index": chunk.index},
            )
            for chunk in chunks
        ]
        self.retriever = BM25Retriever.from_documents(documents)
        self.retriever.k = 3

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """Return the highest-scoring chunks for a non-empty query."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not any(character.isalnum() for character in query):
            raise ValueError("Query must contain at least one letter or number")

        self.retriever.k = top_k
        documents = self.retriever.invoke(query)
        query_terms = set(tokenize(query))
        documents = [
            document
            for document in documents
            if query_terms.intersection(tokenize(document.page_content))
        ]
        documents.sort(
            key=lambda document: len(
                query_terms.intersection(tokenize(document.page_content))
            ),
            reverse=True,
        )
        return [
            SearchResult(
                Chunk(
                    source=document.metadata["source"],
                    index=document.metadata["chunk_index"],
                    text=document.page_content,
                ),
                score=1.0 / (position + 1),
            )
            for position, document in enumerate(documents)
        ]


# Backward-compatible name for examples and existing imports.
TfidfRetriever = LangChainBm25Retriever
