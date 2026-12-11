"""Runs against a real Postgres + pgvector. Skipped unless one is reachable.

Start one with `docker compose up -d db`, then:
    PGVECTOR_TEST_URL=postgresql://rag:rag@localhost:5433/rag pytest tests/test_pgvector.py
"""
import os
import uuid

import numpy as np
import pytest

from app.models import Chunk
from app.store import PgVectorStore

URL = os.environ.get("PGVECTOR_TEST_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set PGVECTOR_TEST_URL to run")

DIM = int(os.environ.get("PGVECTOR_TEST_DIM", 512))  # must match the existing table


def vec(*hot):
    v = np.zeros(DIM, dtype=np.float32)
    for i in hot:
        v[i] = 1.0
    return v / np.linalg.norm(v)


@pytest.fixture
def store():
    s = PgVectorStore(URL, DIM)
    src = f"t_{uuid.uuid4().hex[:8]}.md"
    yield s, src
    s.delete_source(src)


def mk(src, n, text):
    return Chunk(id=f"{src}-{n}", source=src, section="S", content=text)


def test_dimension_mismatch_gives_clear_error():
    PgVectorStore(URL, DIM)  # make sure the table exists with the right size first
    with pytest.raises(RuntimeError, match="can't be mixed"):
        PgVectorStore(URL, DIM + 1)


def test_search_returns_nearest_first(store):
    s, src = store
    s.upsert(
        [mk(src, 1, "cats"), mk(src, 2, "dogs")],
        np.stack([vec(0), vec(1)]),
    )
    hits = [h for h in s.search(vec(0), 100) if h.chunk.source == src]
    assert hits[0].chunk.content == "cats"
    assert hits[0].score > 0.99 > hits[1].score


def test_upsert_is_idempotent_and_delete_removes(store):
    s, src = store
    c = [mk(src, 1, "a")]
    s.upsert(c, np.stack([vec(2)]))
    before = s.count()
    s.upsert(c, np.stack([vec(2)]))
    assert s.count() == before
    assert s.delete_source(src) == 1
    assert s.count() == before - 1
