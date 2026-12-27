"""Core data models shared by every pipeline stage."""

from dataclasses import dataclass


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
