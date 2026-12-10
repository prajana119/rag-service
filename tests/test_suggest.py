import io
import shutil
from pathlib import Path

import pytest

from app.chain import RAGChain
from app.config import Settings
from app.ingest import ingest_directory
from app.providers import FakeEmbedder, FakeLLM, _fake_questions
from app.store import InMemoryStore
from app.suggest import suggest_questions
from app.web import create_flask_app
from tests.conftest import DOCS


def read(name):
    return (Path(DOCS) / name).read_text(encoding="utf-8")


def test_suggestions_are_verified_answerable(chain):
    qs = suggest_questions(chain, "leave_policy.md", read("leave_policy.md"), 3)
    assert 1 <= len(qs) <= 3
    for q in qs:
        r = chain.ask(q)
        assert not r.abstained and r.sources[0].chunk.source == "leave_policy.md"


def test_suggestions_respect_n_and_have_no_duplicates(chain):
    qs = suggest_questions(chain, "leave_policy.md", read("leave_policy.md"), 2)
    assert len(qs) <= 2 and len(set(q.lower() for q in qs)) == len(qs)


def test_headings_give_natural_questions(chain):
    qs = suggest_questions(chain, "leave_policy.md", read("leave_policy.md"), 3)
    assert "What does the document say about annual leave?" in qs


def test_unindexed_document_gets_no_suggestions(chain):
    # Never ingested, so no question can be answered from it: suggest nothing, not dead ends.
    assert suggest_questions(chain, "ghost.md", "# T\n\n## Parking\n- Visitors park free.", 3) == []


def test_headingless_document_falls_back_to_sentence_questions():
    qs = _fake_questions([("Introduction", "Visitor parking is free for two hours.")], 3)
    assert qs and "visitor" in qs[0]


def test_llm_without_proposer_yields_nothing(chain):
    class Mute:
        def generate(self, q, c):
            return "x", []

    chain.llm = Mute()
    assert suggest_questions(chain, "leave_policy.md", read("leave_policy.md")) == []


@pytest.fixture
def web(tmp_path):
    for f in Path(DOCS).glob("*.md"):
        shutil.copy(f, tmp_path / f.name)
    settings = Settings(provider="fake", store="memory", docs_dir=str(tmp_path))
    emb, store = FakeEmbedder(), InMemoryStore()
    ingest_directory(str(tmp_path), emb, store, settings)
    chain = RAGChain(emb, store, FakeLLM(), 4, settings.abstain_threshold)
    return create_flask_app(chain=chain, settings=settings).test_client(), tmp_path


def test_endpoint_groups_by_document(web):
    client, _ = web
    body = client.get("/api/suggestions?n=2").get_json()["suggestions"]
    files = {g["file"] for g in body}
    assert "leave_policy.md" in files
    assert all(len(g["questions"]) <= 2 for g in body)
    leave = next(g for g in body if g["file"] == "leave_policy.md")
    assert leave["questions"]


def test_endpoint_single_file_and_errors(web):
    client, _ = web
    r = client.get("/api/suggestions?file=leave_policy.md").get_json()["suggestions"]
    assert [g["file"] for g in r] == ["leave_policy.md"]
    assert client.get("/api/suggestions?file=nope.md").status_code == 404
    assert client.get("/api/suggestions?n=abc").status_code == 400


def test_n_is_clamped(web):
    client, _ = web
    body = client.get("/api/suggestions?n=999").get_json()["suggestions"]
    assert all(len(g["questions"]) <= 6 for g in body)


def test_suggestions_for_new_upload_and_removed_on_delete(web):
    client, _ = web
    client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"# Parking\n\n## Visitor Parking\n- Visitor parking is free for 2 hours.\n"), "parking.md"), "ingest": "1"},
        content_type="multipart/form-data",
    )
    groups = {g["file"]: g["questions"] for g in client.get("/api/suggestions").get_json()["suggestions"]}
    assert groups["parking.md"]
    client.delete("/api/documents/parking.md")
    groups = {g["file"] for g in client.get("/api/suggestions").get_json()["suggestions"]}
    assert "parking.md" not in groups


def test_cache_does_not_keep_stale_questions_after_reupload(web):
    client, _ = web

    def upload(text):
        client.post(
            "/api/upload",
            data={"file": (io.BytesIO(text), "doc.md"), "ingest": "1"},
            content_type="multipart/form-data",
        )

    upload(b"# D\n\n## Cafeteria Hours\n- The cafeteria opens at 8:00 every weekday.\n")
    first = client.get("/api/suggestions?file=doc.md").get_json()["suggestions"][0]["questions"]
    upload(b"# D\n\n## Gym Access\n- The gym is open from 6am to 10pm daily.\n")
    second = client.get("/api/suggestions?file=doc.md").get_json()["suggestions"][0]["questions"]
    assert any("cafeteria" in q for q in first)
    assert second and all("cafeteria" not in q for q in second)
