"""Vector stores: pgvector (production) and in-memory (tests / offline)."""
from typing import List, Protocol, Sequence

import numpy as np

from app.config import Settings
from app.models import Chunk, ScoredChunk


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None: ...

    def search(self, query: np.ndarray, k: int) -> List[ScoredChunk]: ...

    def count(self) -> int: ...

    def delete_source(self, source: str) -> int:
        """Remove every chunk from this file; return how many were removed."""


class InMemoryStore:
    def __init__(self) -> None:
        self._chunks: dict = {}
        self._vecs: dict = {}

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        for chunk, vec in zip(chunks, embeddings):
            self._chunks[chunk.id] = chunk
            self._vecs[chunk.id] = vec

    def search(self, query: np.ndarray, k: int) -> List[ScoredChunk]:
        if not self._chunks:
            return []
        q = query / (np.linalg.norm(query) or 1.0)
        scored = []
        for cid, vec in self._vecs.items():
            denom = np.linalg.norm(vec) or 1.0
            scored.append(ScoredChunk(self._chunks[cid], float(q @ vec / denom)))
        scored.sort(key=lambda s: -s.score)
        return scored[:k]

    def count(self) -> int:
        return len(self._chunks)

    def delete_source(self, source: str) -> int:
        doomed = [cid for cid, c in self._chunks.items() if c.source == source]
        for cid in doomed:
            del self._chunks[cid]
            del self._vecs[cid]
        return len(doomed)


class PgVectorStore:
    """PostgreSQL + pgvector. Cosine distance with an HNSW index."""

    def __init__(self, url: str, dim: int) -> None:
        import psycopg

        self.url = url
        self.dim = dim
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    section TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL
                )"""
            )
            row = conn.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            ).fetchone()
            if row and row[0] != f"vector({dim})":
                raise RuntimeError(
                    f"The 'chunks' table holds {row[0]} embeddings but the current provider "
                    f"produces {dim}-dim vectors. Embeddings from different models can't be "
                    "mixed: drop the table (or the Docker volume: docker compose down -v) "
                    "and re-ingest."
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
                "ON chunks USING hnsw (embedding vector_cosine_ops)"
            )

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.url, autocommit=True)
        register_vector(conn)
        return conn

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        rows = [
            (c.id, c.source, c.section, c.content, np.asarray(e, dtype=np.float32))
            for c, e in zip(chunks, embeddings)
        ]
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, source, section, content, embedding)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET
                     source = EXCLUDED.source, section = EXCLUDED.section,
                     content = EXCLUDED.content, embedding = EXCLUDED.embedding""",
                rows,
            )

    def search(self, query: np.ndarray, k: int) -> List[ScoredChunk]:
        q = np.asarray(query, dtype=np.float32)
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT id, source, section, content, 1 - (embedding <=> %s) AS score
                   FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
                (q, q, k),
            ).fetchall()
        return [ScoredChunk(Chunk(r[0], r[1], r[2], r[3]), float(r[4])) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def delete_source(self, source: str) -> int:
        with self._connect() as conn:
            return conn.execute(
                "DELETE FROM chunks WHERE source = %s", (source,)
            ).rowcount


def build_store(settings: Settings) -> VectorStore:
    if settings.store == "pgvector":
        return PgVectorStore(settings.database_url, settings.embedding_dim)
    return InMemoryStore()
