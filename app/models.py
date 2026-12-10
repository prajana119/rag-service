from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    content: str


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
