"""Flask server: serves the HTML UI and a small JSON API around the RAG chain.

    python -m app.web            -> http://localhost:5000
"""
import logging
import time
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request, send_from_directory
from pydantic import ValidationError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from app.chain import RAGChain
from app.config import Settings, get_settings
from app.convert import ConversionError, convert_to_markdown, stored_name
from app.ingest import DOC_EXTENSIONS, ingest_directory, ingest_paths
from app.logging_conf import log_event, setup_logging
from app.main import build_chain
from app.schemas import AskRequest
from app.suggest import suggest_questions

log = logging.getLogger("rag.web")
STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 10_000_000  # 10 MB


def create_flask_app(
    chain: Optional[RAGChain] = None, settings: Optional[Settings] = None
) -> Flask:
    settings = settings or get_settings()
    docs_dir = Path(settings.docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    rag = chain or build_chain(settings)

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    def error(message: str, status: int):
        return jsonify({"error": message}), status

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error(f"File too large (max {MAX_UPLOAD_BYTES // 1_000_000} MB).", 413)

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "chunks": rag.store.count()})

    @app.get("/api/documents")
    def documents():
        files = sorted(
            p.name for p in docs_dir.iterdir()
            if p.is_file() and p.suffix.lower() in DOC_EXTENSIONS
        )
        return jsonify({"documents": files, "chunks": rag.store.count()})

    suggestion_cache: dict = {}

    @app.get("/api/suggestions")
    def suggestions():
        """Verified recommended questions, grouped by document."""
        try:
            n = max(1, min(int(request.args.get("n", 3)), 6))
        except ValueError:
            return error("n must be a number.", 400)
        only = request.args.get("file")
        names = sorted(
            p.name for p in docs_dir.iterdir()
            if p.is_file() and p.suffix.lower() in DOC_EXTENSIONS
        )
        if only is not None:
            if only not in names:
                return error("Document not found.", 404)
            names = [only]
        indexed = rag.store.count()
        groups = []
        for name in names:
            text = (docs_dir / name).read_text(encoding="utf-8", errors="replace")
            # Key includes content and index size: re-uploads and new ingests invalidate it.
            key = (name, hash(text), indexed, n)
            if key not in suggestion_cache:
                try:
                    suggestion_cache[key] = suggest_questions(rag, name, text, n)
                except Exception:
                    log.exception("suggestions failed for %s", name)
                    suggestion_cache[key] = []
            groups.append({"file": name, "questions": suggestion_cache[key]})
        return jsonify({"suggestions": groups})

    @app.delete("/api/documents/<path:filename>")
    def delete_document(filename: str):
        # Only a bare, allowed filename that really exists in the docs folder.
        name = secure_filename(filename)
        if (
            not name
            or name != filename
            or Path(name).suffix.lower() not in DOC_EXTENSIONS
        ):
            return error("Invalid document name.", 400)
        path = docs_dir / name
        if not path.is_file():
            return error("Document not found.", 404)
        try:
            path.unlink()
            removed = rag.store.delete_source(name)
        except Exception:
            log.exception("delete failed")
            return error("Delete failed. Check the server log.", 502)
        log_event(log, "delete", file=name, chunks_removed=removed)
        return jsonify({"deleted": name, "chunks_removed": removed})

    @app.post("/api/upload")
    def upload():
        file = request.files.get("file")
        if file is None or not file.filename:
            return error("No file selected.", 400)
        original = secure_filename(file.filename)
        if not original:
            return error("Invalid file name.", 400)
        data = file.read()
        try:
            text = convert_to_markdown(original, data)
        except ConversionError as exc:
            return error(str(exc), 422)
        name = stored_name(original)
        path = docs_dir / name
        path.write_text(text, encoding="utf-8")
        log_event(log, "upload", file=original, saved=name, bytes=len(data), chars=len(text))

        indexed = False
        if request.form.get("ingest", "").lower() in ("1", "true", "on", "yes"):
            try:
                rag.store.delete_source(name)  # drop stale chunks if re-uploading
                ingest_paths([path], rag.embedder, rag.store, settings)
                indexed = True
            except Exception:
                log.exception("ingest after upload failed")
                return error("Saved, but indexing failed. Click Ingest to retry.", 502)
        return jsonify({
            "saved": name, "converted_from": original if name != original else None,
            "characters": len(text), "indexed": indexed,
            "note": "Ready to ask." if indexed else "Click Ingest to make it searchable.",
        })

    @app.post("/api/ingest")
    def ingest():
        try:
            result = ingest_directory(str(docs_dir), rag.embedder, rag.store, settings)
        except Exception:
            log.exception("ingest failed")
            return error("Ingest failed. Check the server log.", 502)
        return jsonify(result)

    @app.post("/api/ask")
    def ask():
        try:
            req = AskRequest.model_validate(request.get_json(silent=True) or {})
        except ValidationError as exc:
            msg = exc.errors()[0]["msg"]
            return error(f"Invalid question: {msg}", 400)
        start = time.perf_counter()
        try:
            result = rag.ask(req.question, req.top_k)
        except Exception:
            log.exception("ask failed")
            return error("The answer service failed. Check the server log.", 502)
        latency = round((time.perf_counter() - start) * 1000, 1)
        log_event(
            log, "ask", abstained=result.abstained, latency_ms=latency,
            top_score=round(result.retrieved[0].score, 3) if result.retrieved else None,
        )
        return jsonify({
            "answer": result.answer,
            "abstained": result.abstained,
            "latency_ms": latency,
            "sources": [
                {"file": s.chunk.source, "section": s.chunk.section,
                 "passage": s.chunk.content, "score": round(s.score, 4)}
                for s in result.sources
            ],
        })

    return app


if __name__ == "__main__":
    setup_logging()
    create_flask_app().run(host="127.0.0.1", port=5000)
