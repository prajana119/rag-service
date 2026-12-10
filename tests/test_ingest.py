from app.ingest import chunk_document, ingest_directory, split_sections
from app.providers import FakeEmbedder
from app.store import InMemoryStore

MD = "# Title\n\n## A\n- one\n- two\n\n## B\n- three\n"


def test_split_sections_by_heading():
    sections = split_sections(MD)
    assert [h for h, _ in sections] == ["A", "B"]
    assert "three" in sections[1][1]


def test_chunks_carry_source_and_section():
    chunks = chunk_document("f.md", MD, 800, 100)
    assert {c.section for c in chunks} == {"A", "B"}
    assert all(c.source == "f.md" and c.content.startswith(c.section) for c in chunks)


def test_long_section_is_split_with_overlap():
    text = "## Long\n" + " ".join(f"word{i}" for i in range(400))
    chunks = chunk_document("f.md", text, 300, 50)
    assert len(chunks) > 1
    assert all(len(c.content) <= 300 + len("Long: ") + 5 for c in chunks)


def test_chunk_ids_are_deterministic():
    a = chunk_document("f.md", MD, 800, 100)
    b = chunk_document("f.md", MD, 800, 100)
    assert [c.id for c in a] == [c.id for c in b]


def test_ingest_is_idempotent(settings):
    emb, store = FakeEmbedder(), InMemoryStore()
    first = ingest_directory(settings.docs_dir, emb, store, settings)
    n = store.count()
    second = ingest_directory(settings.docs_dir, emb, store, settings)
    assert first == second and store.count() == n and n > 0
