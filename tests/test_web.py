import io

import pytest

from app.chain import RAGChain
from app.config import Settings
from app.providers import FakeEmbedder, FakeLLM
from app.store import InMemoryStore
from app.web import create_flask_app


@pytest.fixture
def web(tmp_path):
    settings = Settings(provider="fake", store="memory", docs_dir=str(tmp_path))
    chain = RAGChain(FakeEmbedder(), InMemoryStore(), FakeLLM(), 4, settings.abstain_threshold)
    return create_flask_app(chain=chain, settings=settings).test_client(), tmp_path


def upload(client, name, content):
    return client.post(
        "/api/upload",
        data={"file": (io.BytesIO(content), name)},
        content_type="multipart/form-data",
    )


def test_index_page_served(web):
    client, _ = web
    r = client.get("/")
    assert r.status_code == 200 and b"Policy Q&amp;A" in r.data


def test_upload_ingest_ask_flow(web):
    client, tmp = web
    assert upload(client, "canteen.txt", b"The cafeteria opens at 8:00 every weekday.").status_code == 200
    assert (tmp / "canteen.txt").exists()
    assert client.get("/api/documents").get_json()["documents"] == ["canteen.txt"]

    # Before ingest nothing is searchable, so it must refuse.
    before = client.post("/api/ask", json={"question": "When does the cafeteria open?"}).get_json()
    assert before["abstained"] is True

    ing = client.post("/api/ingest").get_json()
    assert ing == {"documents": 1, "chunks": 1}

    after = client.post("/api/ask", json={"question": "When does the cafeteria open?"}).get_json()
    assert after["abstained"] is False and "8:00" in after["answer"]
    assert after["sources"][0]["file"] == "canteen.txt"


def test_delete_removes_file_and_search_results(web):
    client, tmp = web
    upload(client, "canteen.txt", b"The cafeteria opens at 8:00 every weekday.")
    client.post("/api/ingest")
    q = {"question": "When does the cafeteria open?"}
    assert client.post("/api/ask", json=q).get_json()["abstained"] is False

    r = client.delete("/api/documents/canteen.txt")
    assert r.status_code == 200
    assert r.get_json() == {"deleted": "canteen.txt", "chunks_removed": 1}
    assert not (tmp / "canteen.txt").exists()
    assert client.get("/api/documents").get_json() == {"documents": [], "chunks": 0}
    # Gone from search immediately, without a re-ingest or restart.
    assert client.post("/api/ask", json=q).get_json()["abstained"] is True


def test_delete_missing_and_invalid(web):
    client, tmp = web
    assert client.delete("/api/documents/nope.txt").status_code == 404
    assert client.delete("/api/documents/notes.exe").status_code == 400
    assert client.delete("/api/documents/..%2Fsecret.txt").status_code in (400, 404)
    outside = tmp.parent / "secret.txt"
    outside.write_text("keep me")
    client.delete("/api/documents/../secret.txt")
    assert outside.exists()


def test_delete_only_affects_that_file(web):
    client, tmp = web
    upload(client, "a.txt", b"The cafeteria opens at 8:00 every weekday.")
    upload(client, "b.txt", b"Visitor parking is free for the first 2 hours.")
    client.post("/api/ingest")
    client.delete("/api/documents/a.txt")
    r = client.post("/api/ask", json={"question": "How long is visitor parking free?"}).get_json()
    assert r["abstained"] is False and r["sources"][0]["file"] == "b.txt"


def test_rejects_bad_extension(web):
    client, _ = web
    r = upload(client, "evil.exe", b"x")
    assert r.status_code == 422 and "not supported" in r.get_json()["error"]


def test_rejects_empty_and_non_utf8(web):
    client, _ = web
    assert upload(client, "a.txt", b"   ").status_code == 422
    assert upload(client, "b.txt", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").status_code == 422


def test_rejects_oversize(web):
    client, _ = web
    r = upload(client, "big.txt", b"a" * 10_500_000)
    assert r.status_code == 413


def test_filename_cannot_escape_docs_dir(web):
    client, tmp = web
    upload(client, "../../escape.txt", b"hello world policy text")
    assert not (tmp.parent / "escape.txt").exists()
    assert (tmp / "escape.txt").exists()


def test_ask_validation(web):
    client, _ = web
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 400
    assert client.post("/api/ask", json={}).status_code == 400
    assert client.post("/api/ask", json={"question": "valid question", "top_k": 99}).status_code == 400


def test_no_file_selected(web):
    client, _ = web
    assert client.post("/api/upload", data={}, content_type="multipart/form-data").status_code == 400


def upload_ingest(client, name, content):
    return client.post(
        "/api/upload",
        data={"file": (io.BytesIO(content), name), "ingest": "1"},
        content_type="multipart/form-data",
    )


def test_pdf_upload_converts_indexes_and_answers(web):
    from tests.test_convert import make_pdf

    client, tmp = web
    r = upload_ingest(client, "refunds.pdf", make_pdf("Refunds take 14 days to process"))
    body = r.get_json()
    assert r.status_code == 200 and body["saved"] == "refunds.pdf.md"
    assert body["converted_from"] == "refunds.pdf" and body["indexed"] is True
    assert (tmp / "refunds.pdf.md").read_text(encoding="utf-8").startswith("Refunds")
    ans = client.post("/api/ask", json={"question": "How many days do refunds take?"}).get_json()
    assert ans["abstained"] is False and ans["sources"][0]["file"] == "refunds.pdf.md"


def test_docx_xlsx_pptx_upload(web):
    from tests.test_convert import make_docx, make_pptx, make_xlsx

    client, _ = web
    for name, data in [
        ("a.docx", make_docx("The cafeteria opens at 8:00")),
        ("b.xlsx", make_xlsx()),
        ("c.pptx", make_pptx("Launch moves to March")),
    ]:
        assert upload_ingest(client, name, data).status_code == 200, name
    assert sorted(client.get("/api/documents").get_json()["documents"]) == [
        "a.docx.md", "b.xlsx.md", "c.pptx.md",
    ]


def test_reupload_replaces_old_passages(web):
    client, _ = web
    upload_ingest(client, "n.txt", b"The cafeteria opens at 8:00 every weekday.")
    upload_ingest(client, "n.txt", b"The cafeteria opens at 9:30 every weekday.")
    ans = client.post("/api/ask", json={"question": "When does the cafeteria open?"}).get_json()
    assert "9:30" in ans["answer"] and "8:00" not in ans["answer"]
    assert client.get("/api/health").get_json()["chunks"] == 1


def test_upload_without_ingest_flag_does_not_index(web):
    client, _ = web
    body = upload(client, "n.txt", b"The cafeteria opens at 8:00 every weekday.").get_json()
    assert body["indexed"] is False and client.get("/api/health").get_json()["chunks"] == 0


def test_corrupt_docx_upload_is_422_and_saves_nothing(web):
    client, tmp = web
    r = upload(client, "bad.docx", b"not a real docx")
    assert r.status_code == 422 and list(tmp.iterdir()) == []
