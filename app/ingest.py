"""Load -> chunk -> embed -> store. Idempotent: chunk ids are content hashes."""
import hashlib
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings
from app.models import Chunk
from app.providers import Embedder, build_providers
from app.store import VectorStore, build_store

log = logging.getLogger("rag.ingest")

DOC_EXTENSIONS = {".md", ".txt"}


def split_sections(markdown: str) -> List[Tuple[str, str]]:
    """Split markdown into (heading, body) pairs on '#'/'##' headings."""
    sections: List[Tuple[str, str]] = []
    heading, buf = "Introduction", []
    for line in markdown.splitlines():
        m = re.match(r"^#{1,3}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def chunk_document(
    source: str, text: str, chunk_size: int, chunk_overlap: int
) -> List[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: List[Chunk] = []
    for heading, body in split_sections(text):
        for i, piece in enumerate(splitter.split_text(body)):
            # Prefix the section so retrieval sees the topic of the passage.
            content = f"{heading}: {piece}"
            cid = hashlib.sha256(f"{source}|{heading}|{i}|{content}".encode()).hexdigest()[:32]
            chunks.append(Chunk(cid, source, heading, content))
    return chunks


def ingest_directory(
    docs_dir: str, embedder: Embedder, store: VectorStore, settings: Settings
) -> Dict[str, int]:
    paths = sorted(
        p for p in Path(docs_dir).iterdir()
        if p.is_file() and p.suffix.lower() in DOC_EXTENSIONS
    ) if Path(docs_dir).is_dir() else []
    if not paths:
        log.warning("no documents found in %s; every question will be refused", docs_dir)
    return ingest_paths(paths, embedder, store, settings)


def ingest_paths(
    paths: List[Path], embedder: Embedder, store: VectorStore, settings: Settings
) -> Dict[str, int]:
    """Ingest specific files (used to index a fresh upload without re-embedding everything)."""
    chunks: List[Chunk] = []
    for path in paths:
        chunks.extend(
            chunk_document(
                path.name,
                path.read_text(encoding="utf-8"),
                settings.chunk_size,
                settings.chunk_overlap,
            )
        )
    if chunks:
        embeddings = embedder.embed([c.content for c in chunks])
        store.upsert(chunks, embeddings)
    log.info("ingested documents=%d chunks=%d", len(paths), len(chunks))
    return {"documents": len(paths), "chunks": len(chunks)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    emb, _ = build_providers(s)
    result = ingest_directory(s.docs_dir, emb, build_store(s), s)
    print(result)
    sys.exit(0)
