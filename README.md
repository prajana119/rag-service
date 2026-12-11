# Production RAG Service with Answer-Quality Tests

A FastAPI service that answers questions over enterprise policy documents and
cites the source passage for each answer. Retrieval and answer quality are
scored by an eval set on every change.

```
 docs (md) -> chunk (by section, 800 chars, 100 overlap) -> embed -> pgvector
 question  -> embed -> top-k cosine search -> LLM (context only) -> answer + real sources
                         |
                         +-- best score < threshold -> abstain, no LLM call
```

**Stack:** Python, FastAPI, Flask, LangChain (splitters, OpenAI wrappers), PostgreSQL + pgvector, Docker, Pydantic, Pytest, GitHub Actions.

New to the code? Read [BEGINNERS_GUIDE.md](BEGINNERS_GUIDE.md).

## Quick start (offline, no key, no database)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                      # 67 tests
python -m evals.run_eval       # quality gate (exits 1 on regression)
uvicorn app.main:app --reload  # JSON API + Swagger docs at http://localhost:8000/docs (8001 when run through Docker Compose)
python -m app.web              # web UI at http://localhost:5000
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "When can I fly business class?"}'
```
Offline mode uses a deterministic hashed bag-of-words embedder and an extractive
answerer (`PROVIDER=fake`, `STORE=memory`), so tests and CI are free and reproducible.

## Production mode (OpenAI + pgvector)
```bash
cp .env.example .env     # set PROVIDER=openai and OPENAI_API_KEY
docker compose up --build
```
Compose starts `pgvector/pgvector:pg16` (host port 5433) and the API (host port **8001**, docs at
http://localhost:8001/docs; `STORE=pgvector`, indexing `data/sample_policies`); documents are
ingested on first start, or call `POST /ingest`. Re-ingesting is idempotent (chunk ids are content hashes).

## Web UI (Flask)
`python -m app.web` serves a page where you can:
- **Upload** PDF, Word, PowerPoint, Excel, HTML, EPUB, CSV, JSON, XML, YAML, Markdown or text files (10 MB max). They are converted to Markdown with [markitdown](https://github.com/microsoft/markitdown) and indexed.
- **Delete** a document: removes the file and its passages from the search index.
- **Ask** questions and see cited source passages.
- Get **suggested questions** per document. Each suggestion is verified against the real search, so it always has an answer.

Uploads go to `data/policies/` (git-ignored). Not supported: scanned PDFs and images (no OCR). The web UI has no authentication; do not expose it publicly as is.

## API (FastAPI)
| Endpoint | Purpose |
|---|---|
| `POST /ask` `{question, top_k?}` | `{answer, abstained, sources[{file, section, passage, score}], latency_ms}` |
| `POST /ingest` | re-index `data/policies` |
| `GET /health` | status + chunk count |

Input is validated with Pydantic (3-500 chars, `top_k` 1-10). Every request gets an
`X-Request-ID` and a JSON log line (latency, status, retrieved chunk ids, top score).
Provider or database failures return `502`.

## Design decisions
- **Citations are real:** `sources` are the retrieved chunks the model reports using, never model-written quotes.
- **Abstention:** below the similarity threshold the service says it doesn't know and skips the LLM call; the prompt also instructs the model to abstain when the context lacks the answer.
- **Section-aware chunking:** chunks never cross headings, and each is prefixed with its heading so retrieval sees the topic.

## Evaluation
`evals/eval_set.jsonl` has 24 answerable and 5 unanswerable questions over 6 policy documents.

| Metric | Meaning |
|---|---|
| hit_rate@4 | expected source file appears in top-4 retrieved |
| MRR | rank of the expected source |
| answer_accuracy | answer contains expected facts (keyword match; plus an LLM judge when `PROVIDER=openai`) |
| abstain_accuracy | unanswerable questions correctly refused |

Results, offline mode (`python -m evals.run_eval`): hit_rate@4 **1.00**, MRR **0.958**,
answer_accuracy **0.958**, abstain_accuracy **1.00**. The one miss ("minimum password length" vs
"at least 14 characters") is a vocabulary gap the lexical offline embedder can't bridge. Re-run with
`PROVIDER=openai` and record those numbers here; they are the ones to quote.

`tests/test_eval_gate.py` and `.github/workflows/ci.yml` run the thresholds on every push.

## Layout
```
app/        main.py (FastAPI) web.py (Flask UI+API) chain.py (RAG) convert.py suggest.py providers.py store.py ingest.py schemas.py config.py logging_conf.py
evals/      eval_set.jsonl, run_eval.py
tests/      ingest, chain, API, web, conversion, suggestions, eval gate
data/sample_policies/   fixed sample documents used by tests and the eval
data/policies/          your uploads (git-ignored)
```
