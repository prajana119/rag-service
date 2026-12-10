import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request

from app.chain import RAGChain
from app.config import Settings, get_settings
from app.ingest import ingest_directory
from app.logging_conf import log_event, setup_logging
from app.providers import build_providers
from app.schemas import AskRequest, AskResponse, IngestResponse, Source
from app.store import build_store

log = logging.getLogger("rag.api")


def build_chain(settings: Settings) -> RAGChain:
    embedder, llm = build_providers(settings)
    store = build_store(settings)
    if settings.auto_ingest and store.count() == 0:
        ingest_directory(settings.docs_dir, embedder, store, settings)
    return RAGChain(
        embedder, store, llm, settings.top_k, settings.abstain_threshold
    )


def create_app(
    chain: Optional[RAGChain] = None, settings: Optional[Settings] = None
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        app.state.chain = chain or build_chain(settings)
        yield

    app = FastAPI(title="Policy RAG Service", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception(
                "unhandled error",
                extra={"extra_fields": {"request_id": request_id, "path": request.url.path}},
            )
            raise
        latency = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        log_event(
            log, "request",
            request_id=request_id, method=request.method,
            path=request.url.path, status=response.status_code, latency_ms=latency,
        )
        return response

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": app.state.chain.store.count()}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        start = time.perf_counter()
        try:
            result = app.state.chain.ask(req.question, req.top_k)
        except Exception as exc:  # provider / database failure
            log.exception("ask failed")
            raise HTTPException(status_code=502, detail="upstream failure") from exc
        latency = round((time.perf_counter() - start) * 1000, 1)
        log_event(
            log, "ask",
            abstained=result.abstained,
            retrieved_ids=[s.chunk.id[:8] for s in result.retrieved],
            top_score=round(result.retrieved[0].score, 3) if result.retrieved else None,
            latency_ms=latency,
        )
        return AskResponse(
            answer=result.answer,
            abstained=result.abstained,
            sources=[
                Source(
                    file=s.chunk.source, section=s.chunk.section,
                    passage=s.chunk.content, score=round(s.score, 4),
                )
                for s in result.sources
            ],
            latency_ms=latency,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest():
        c = app.state.chain
        return ingest_directory(settings.docs_dir, c.embedder, c.store, settings)

    return app


app = create_app()
