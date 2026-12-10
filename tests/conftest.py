from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.chain import RAGChain
from app.config import Settings
from app.ingest import ingest_directory
from app.main import create_app
from app.providers import FakeEmbedder, FakeLLM
from app.store import InMemoryStore

# Fixed sample documents. Deliberately NOT data/policies, which users add to and delete from.
DOCS = str(Path(__file__).parent.parent / "data" / "sample_policies")


@pytest.fixture
def settings():
    return Settings(provider="fake", store="memory", docs_dir=DOCS)


@pytest.fixture
def chain(settings):
    emb, store = FakeEmbedder(), InMemoryStore()
    ingest_directory(DOCS, emb, store, settings)
    return RAGChain(emb, store, FakeLLM(), top_k=4, min_score=settings.abstain_threshold)


@pytest.fixture
def client(chain, settings):
    with TestClient(create_app(chain=chain, settings=settings)) as c:
        yield c
