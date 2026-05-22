from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoadedDocument:
    source_path: Path
    file_name: str
    text: str


@dataclass(frozen=True)
class TextChunk:
    id: str
    doc_id: str
    text: str
    chunk_index: int
    source_name: str


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source_name: str
    chunk_index: int
    distance: float | None = None


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[RetrievedChunk]
