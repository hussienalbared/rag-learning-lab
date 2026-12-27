"""Small text utilities used throughout the RAG pipeline."""

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import TextSplitter

from rag_lab.models import Chunk


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SUPPORTED_SUFFIXES = {".md", ".txt"}


def tokenize(text: str) -> list[str]:
    """Normalize text into simple lowercase alphanumeric terms."""
    return TOKEN_PATTERN.findall(text.casefold())


def chunk_text(
    text: str, source: str, chunk_size: int = 100, overlap: int = 20
) -> list[Chunk]:
    """Split text with a LangChain TextSplitter that uses word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    class WordOverlapTextSplitter(TextSplitter):
        def split_text(self, text: str) -> list[str]:
            words = text.split()
            chunks = []
            step = chunk_size - overlap
            for start in range(0, len(words), step):
                window = words[start : start + chunk_size]
                if not window:
                    break
                chunks.append(" ".join(window))
                if start + chunk_size >= len(words):
                    break
            return chunks

    splitter = WordOverlapTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    documents = splitter.create_documents([text], metadatas=[{"source": source}])
    return [
        Chunk(source=source, index=index, text=document.page_content)
        for index, document in enumerate(documents)
    ]


class DocumentLoader:
    """Load supported documents and return stable source names."""

    def __init__(self, directory: Path):
        self.directory = directory

    def load(self) -> list[tuple[str, str]]:
        if not self.directory.is_dir():
            raise FileNotFoundError(
                f"Document directory does not exist: {self.directory}"
            )

        documents = []
        for path in sorted(self.directory.rglob("*")):
            if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES:
                loaded = TextLoader(str(path), encoding="utf-8").load()
                text = loaded[0].page_content if loaded else ""
                if path.suffix.casefold() == ".md":
                    text = re.sub(r"(?m)^#{1,6}\s+.*(?:\n|$)", "", text)
                documents.append(
                    (path.relative_to(self.directory).as_posix(), text)
                )
        return documents
