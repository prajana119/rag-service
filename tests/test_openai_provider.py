"""OpenAI path tested with stand-ins for the LangChain classes: no network, no real key."""
import json
import sys
import types

import numpy as np
import pytest

from app.config import Settings
from app.models import Chunk, ScoredChunk
from app.providers import ABSTAIN, build_providers


class StubEmb:
    def __init__(self, model, api_key):
        self.model, self.api_key = model, api_key

    def embed_documents(self, texts):
        return [[float(len(t))] * 1536 for t in texts]


class StubChat:
    reply = "{}"
    last = None

    def __init__(self, model, temperature, api_key):
        self.model = model

    def bind(self, **kw):
        self.kw = kw
        return self

    def invoke(self, messages):
        StubChat.last = messages
        return types.SimpleNamespace(content=StubChat.reply)


@pytest.fixture(autouse=True)
def stub_langchain(monkeypatch):
    mod = types.ModuleType("langchain_openai")
    mod.OpenAIEmbeddings, mod.ChatOpenAI = StubEmb, StubChat
    monkeypatch.setitem(sys.modules, "langchain_openai", mod)


def settings(key="sk-real-looking-123"):
    return Settings(provider="openai", store="memory", openai_api_key=key)


def chunks():
    return [ScoredChunk(Chunk("a", "f.md", "S", "Sick leave is 12 days."), 0.9)]


@pytest.mark.parametrize("key", ["", "  ", "sk-REPLACE_ME", "your-key-here"])
def test_missing_or_placeholder_key_is_rejected(key):
    with pytest.raises(RuntimeError, match="real OPENAI_API_KEY"):
        build_providers(settings(key))


def test_embedder_returns_matrix_with_configured_dim():
    emb, _ = build_providers(settings())
    out = emb.embed(["a", "bb"])
    assert out.shape == (2, 1536) and out.dtype == np.float32
    assert emb.dim == settings().embedding_dim == 1536


def test_llm_parses_json_answer_and_sources():
    _, llm = build_providers(settings())
    StubChat.reply = json.dumps({"answer": "12 days", "sources": [1]})
    assert llm.generate("How many sick days?", chunks()) == ("12 days", [1])  # 1-based, as numbered in the prompt
    system, human = StubChat.last
    assert "Sick leave is 12 days." in human[1]


def test_llm_non_json_output_degrades_to_text_without_sources():
    _, llm = build_providers(settings())
    StubChat.reply = "not json at all"
    answer, sources = llm.generate("q?", chunks())
    assert answer == "not json at all" and sources == []
    StubChat.reply = "   "
    assert llm.generate("q?", chunks()) == (ABSTAIN, [])


def test_llm_proposes_questions_and_survives_bad_json():
    _, llm = build_providers(settings())
    StubChat.reply = json.dumps({"questions": ["How many sick days?", 5, "  "]})
    assert llm.propose_questions([("S", "Sick leave is 12 days.")], 3) == ["How many sick days?"]
    StubChat.reply = "oops"
    assert llm.propose_questions([("S", "x")], 3) == []
