"""Compatibility entry point for the original single-file interface."""

from rag_lab.cli import main
from rag_lab.generators import (
    ExtractiveAnswerGenerator,
    LLMError,
    OllamaChatGenerator,
    OpenAIChatGenerator,
)
from rag_lab.models import Chunk, SearchResult
from rag_lab.pipeline import RAGPipeline
from rag_lab.retriever import TfidfRetriever
from rag_lab.text_utils import DocumentLoader, chunk_text, tokenize


def extractive_answer(query: str, results: list[SearchResult]) -> str:
    return ExtractiveAnswerGenerator().generate(query, results)


def load_documents(directory):
    return DocumentLoader(directory).load()


if __name__ == "__main__":
    main()
