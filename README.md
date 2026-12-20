# docintel-backend

Async FastAPI backend for ingesting documents (`.pdf`, `.md`, `.txt`), indexing them in PostgreSQL (`pgvector` + full-text search), and running hybrid retrieval with grounded citations.

Built with Python 3.12, FastAPI, SQLAlchemy 2.0 (`asyncpg`), Alembic, PostgreSQL (`pgvector`), Redis, and the Gemini REST API.

## Architecture

```text
Client
  -> FastAPI (app factory + lifespan, X-API-Key auth, X-Request-ID logging)
       |-> Redis: atomic Lua rate limiter + SHA-256 response cache (fail-open)
       |-> PostgreSQL: documents (SHA-256 dedup), chunks (HNSW 768-dim + GIN tsvector), request_logs
       '-> httpx.AsyncClient pool -> Gemini API (retries w/ backoff, batched embeddings, SSE streaming)
```

## Design Notes

A few specific choices made while building this:

- **Releasing DB transactions before external HTTP calls:** During ingestion and RAG queries, the initial read transaction is explicitly closed (`session.rollback()`) before calling Gemini for embeddings or generation so connections do not sit `idle in transaction` in the pool.
- **L2 normalization on truncated embeddings:** Chunks are embedded with `gemini-embedding-001` at `outputDimensionality=768` (down from 3072) to cut vector storage and HNSW RAM usage by 4x, then manually L2-normalized so cosine similarity stays accurate. Document ingestion uses `RETRIEVAL_DOCUMENT` (with title) and search uses `RETRIEVAL_QUERY`.
- **Non-blocking uploads & dedup races:** `pypdf` extraction runs inside `asyncio.to_thread` so large PDFs do not stall the event loop. Text is normalized (including stripping `\x00` bytes that Postgres rejects) before SHA-256 hashing. Duplicate concurrent uploads fall back to catching `IntegrityError` on the unique hash index and returning the existing record.
- **Zero-downtime HNSW migration:** The `pgvector` HNSW index (`m=16`, `ef_construction=64`, `vector_cosine_ops`) is created inside an Alembic `autocommit_block()` using `CREATE INDEX CONCURRENTLY` so writes are not locked during migration.
- **Hybrid search & fallback:** `POST /api/v1/search` runs dense cosine search (`<=>`) alongside PostgreSQL `websearch_to_tsquery` + `ts_rank_cd` over a pre-computed GIN `tsvector` column, merging both lists with weighted Reciprocal Rank Fusion (`k=60`). If the embedding API fails during a `hybrid` query, the endpoint degrades to keyword results and sets `degraded_to_keyword: true`.
- **Strict grounding & SSE framing:** `POST /api/v1/query/stream` emits the `citations` frame before token deltas, validates inline `[n]` references on completion, and abstains immediately (zero LLM calls) when retrieval returns no hits. Responses include `X-Accel-Buffering: no` and check client disconnects to avoid burning upstream tokens on closed sockets.
- **Fail-open Redis:** Caching (only for `temperature == 0.0`) and Lua rate limiting fail open on Redis timeouts or connection errors so a Redis outage does not take down the API.

## Endpoints (`/api/v1`)

| Method | Path | Notes |
| :--- | :--- | :--- |
| `GET` | `/healthz`, `/readyz` | Liveness probe (no auth) and live Postgres/Redis readiness check |
| `POST` | `/documents` | JSON text ingestion with dedup, recursive overlapping chunking, and embeddings |
| `POST` | `/documents/upload` | Multipart upload for `.pdf`, `.md`, and `.txt` (10 MB limit) |
| `GET` | `/documents`, `/documents/{id}` | Paginated listing (single-query chunk counts) and chunk inspection |
| `POST` | `/documents/{id}/embed` | Idempotent backfill for chunks where `embedding IS NULL` |
| `DELETE` | `/documents/{id}` | Cascade-deletes document and chunks |
| `POST` | `/search` | `hybrid`, `vector`, or `keyword` retrieval with optional `document_ids` filter |
| `POST` | `/query`, `/query/stream` | Grounded Q&A with `[n]` citations, abstention, and SSE streaming |
| `POST` | `/eval/retrieval` | Benchmarks `Hit@K`, `Recall@K`, `MRR`, `nDCG@K`, and `p95` latency across modes |
| `POST` | `/generate`, `/generate/stream` | Cached/rate-limited generation and raw SSE streaming with TTFT |
| `POST` | `/extract` | Structured JSON extraction validated against Pydantic v2 schemas |
| `GET` | `/telemetry/summary` | Request counts, weighted latency, token totals, and estimated USD cost |

## Example Usage

Ingest a document:

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-1" \
  -d '{
    "title": "Database Notes",
    "content": "PostgreSQL pgvector supports HNSW indexes for cosine similarity search."
  }'
```

Run a grounded query:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-1" \
  -d '{
    "question": "Which index type does pgvector use for cosine search?",
    "mode": "hybrid",
    "top_k": 5
  }'
```

## Local Setup

1. Copy `.env.example` to `.env` and fill in your credentials:

```env
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSIONS=768
EMBEDDING_BATCH_SIZE=100
EMBED_ON_INGEST=true

DATABASE_URL=postgresql+asyncpg://user:pass@host/dbname
REDIS_URL=rediss://default:token@host:6379
API_KEYS=dev-key-1
```

2. Install dependencies, run migrations, and start the server:

```bash
uv sync --frozen
uv run alembic upgrade head
uv run uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000 --reload
```

Swagger UI runs at `http://localhost:8000/docs`.

3. Or run via Docker (multi-stage `uv` build, non-root user):

```bash
docker build -t docintel-backend .
docker run --rm -p 8000:8000 --env-file .env docintel-backend
```

## Tests & CI

The test suite has **62 offline async tests** using `httpx.MockTransport` and dependency overrides (no live database, Redis, or Gemini credentials required). GitHub Actions runs Ruff, Pytest, and a Docker build + `/healthz` smoke test on every push.

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run pytest -v
```

## Known Limits & Next Steps

- PDF parsing currently runs in-process via `asyncio.to_thread`; larger files (>10 MB) or OCR-heavy scans should be pushed to an async worker queue (e.g., ARQ or Celery).
- Filtered HNSW queries (`document_ids`) can suffer post-filtering recall drops on very small subsets; next step is setting `SET LOCAL hnsw.iterative_scan = relaxed_order` on `pgvector >= 0.8`.
- Adding a small golden dataset script to publish reproducible `Recall@5` and `MRR` numbers comparing `vector`, `keyword`, and `hybrid` modes.