# docintel-backend

Async FastAPI backend for ingesting documents (`.pdf`, `.md`, `.txt`), indexing them in PostgreSQL (`pgvector` + full-text search), and running hybrid retrieval with grounded citations.

Built with Python 3.12, FastAPI, SQLAlchemy 2.0 (`asyncpg`), Alembic, PostgreSQL (`pgvector`), Redis, and the Gemini REST API.

## Live Demo & Benchmarks

- **OpenAPI Docs:** https://docintel-backend-d8ut.onrender.com/docs
- **Readiness Check:** https://docintel-backend-d8ut.onrender.com/api/v1/readyz (Render free tier spins down after 15 min idle; first request takes ~1 min to wake up)

### Retrieval (14 docs, 16 queries, Top-5)

| Mode | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector` (`pgvector` HNSW, 768-dim L2-norm) | 1.000 | 1.000 | 0.938 | 0.954 | 727.69 | 1139.06 |
| `keyword` (GIN `tsvector` + OR fallback) | 1.000 | 1.000 | 0.922 | 0.941 | 233.75 | 279.42 |
| `hybrid` (RRF, `k=60`) | 1.000 | 1.000 | 0.958 | 0.969 | 831.81 | 953.52 |

- **OR-relaxed lexical fallback:** Adding a strict-first, OR-fallback keyword query lifted `keyword` from `0.438` Hit@5/MRR (strict implicit-AND) to `1.000` Hit@5 and `0.922` MRR.
- **Hybrid vs. single modes:** `hybrid` beat `vector` by `+0.0208` MRR (exact ticket IDs in similar postmortems tripped dense search) and `keyword` by `+0.0365` MRR.
- **Redis response cache (`/api/v1/generate`, `temperature=0.0`):** 5/5 warm hits dropped latency from `4033 ms` cold to `971 ms` avg (3.8x faster, zero upstream LLM calls). Warm hits stay near 1 s because request telemetry still writes synchronously to remote Neon Postgres.
- **Async ingestion (`POST /api/v1/jobs/documents`):** Returns `202 Accepted` and enqueues jobs onto a Redis `BLMOVE` list so `python -m app.worker` handles the ~9.5 s cloud embedding and Postgres write off the request path.

## Architecture

```text
Client
  -> FastAPI (app factory + lifespan, X-API-Key auth, X-Request-ID logging)
       |-> Redis: atomic Lua rate limiter + SHA-256 cache (fail-open) + BLMOVE job queue (fail-closed)
       |-> PostgreSQL: documents (SHA-256 dedup), chunks (HNSW 768-dim + GIN tsvector), request_logs
       '-> httpx.AsyncClient pool -> Gemini API (retries w/ backoff, batched embeddings, SSE streaming)

Background Worker (python -m app.worker)
  -> Redis BLMOVE (queue -> processing) -> pypdf/chunking -> Gemini embeddings -> PostgreSQL
```

## Design Notes

A few specific choices made while building this:

- **Releasing DB transactions before external HTTP calls:** During ingestion, search reranking, and RAG queries, the initial read transaction is explicitly closed (`session.rollback()`) before calling Gemini so connections do not sit `idle in transaction` in the pool.
- **L2 normalization on truncated embeddings:** Chunks are embedded with `gemini-embedding-001` at `outputDimensionality=768` (down from 3072) to cut vector storage and HNSW RAM usage by 4x, then manually L2-normalized so cosine similarity stays accurate. Ingestion uses `RETRIEVAL_DOCUMENT` (with title) and search uses `RETRIEVAL_QUERY`.
- **Non-blocking uploads & dedup races:** `pypdf` extraction runs inside `asyncio.to_thread` so PDFs do not stall the event loop. Text is normalized (including stripping `\x00` bytes that Postgres rejects) before SHA-256 hashing. Duplicate concurrent uploads catch `IntegrityError` on the unique hash index and return the existing record.
- **Zero-downtime HNSW migration & filtered recall:** The `pgvector` HNSW index (`m=16`, `ef_construction=64`, `vector_cosine_ops`) is created inside an Alembic `autocommit_block()` using `CREATE INDEX CONCURRENTLY`. When `document_ids` filters are passed, vector search runs `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` inside a savepoint (falling back cleanly on `pgvector < 0.8`) and re-sorts rows by exact cosine distance.
- **Hybrid search, lexical fallback & reranking:** `POST /api/v1/search` runs dense cosine search (`<=>`) alongside `websearch_to_tsquery` + `ts_rank_cd` (backfilling with an OR-joined query when strict AND returns too few rows), fusing both with weighted RRF (`k=60`). Passing `rerank: true` runs a second-stage structured LLM pass over top candidates and fails open to RRF order on upstream errors. Embedding failures during `hybrid` search degrade to keyword results with `degraded_to_keyword: true`.
- **Strict grounding & SSE framing:** `POST /api/v1/query/stream` emits the `citations` frame before token deltas, validates inline `[n]` references on completion, and abstains immediately (zero LLM calls) when retrieval returns no hits. Responses set `X-Accel-Buffering: no` and check client disconnects to avoid burning tokens on closed sockets.
- **Fail-open cache vs. fail-closed queue:** Caching (`temperature == 0.0` only) and Lua rate limiting fail open on Redis errors so an outage does not take down the API. Job submission (`/api/v1/jobs/*`) fails closed with `503` so jobs are never silently dropped, and the worker moves job IDs via `BLMOVE` with startup requeuing of stranded in-flight jobs.

## Endpoints (`/api/v1`)

| Method | Path | Notes |
| :--- | :--- | :--- |
| `GET` | `/healthz`, `/readyz` | Liveness probe (no auth) and live Postgres/Redis readiness check |
| `POST` | `/documents` | Synchronous JSON text ingestion with dedup, chunking, and embeddings |
| `POST` | `/documents/upload` | Synchronous multipart upload for `.pdf`, `.md`, and `.txt` (10 MB limit) |
| `POST` | `/jobs/documents`, `/jobs/documents/upload` | Async Redis-queued ingestion returning `202 Accepted` + `Location` header |
| `GET` | `/jobs/{job_id}`, `/jobs/queue/stats` | Job status polling (`queued`, `processing`, `completed`, `failed`) and queue depth |
| `GET` | `/documents`, `/documents/{id}` | Paginated listing (single-query chunk counts) and chunk inspection |
| `POST` | `/documents/{id}/embed` | Idempotent backfill for chunks where `embedding IS NULL` |
| `DELETE` | `/documents/{id}` | Cascade-deletes document and chunks |
| `POST` | `/search` | `hybrid`, `vector`, or `keyword` search with `document_ids` filter and optional `rerank` |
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

Run the standalone ingestion worker (in a second terminal):

```bash
uv run python -m app.worker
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

3. Run the live retrieval and cache benchmark:

```bash
uv run python scripts/benchmark_retrieval.py --base-url [http://127.0.0.1:8000](http://127.0.0.1:8000)
```

4. Or run via Docker (multi-stage `uv` build, non-root user):

```bash
docker build -t docintel-backend .
docker run --rm -p 8000:8000 --env-file .env docintel-backend
```

## Tests & CI

The test suite has **77 offline async tests** using `httpx.MockTransport`, in-memory Redis fakes, and dependency overrides (no live database, Redis, or Gemini credentials required). GitHub Actions runs Ruff, Pytest, and a Docker build + `/healthz` smoke test on every push.

```bash
uv run ruff format --check src tests scripts
uv run ruff check src tests scripts
uv run pytest -v
```

## Known Limits & Next Steps

- Request telemetry (`request_logs`) writes synchronously on cache hits, which keeps warm Redis hits around ~970 ms over remote Neon Postgres; moving logging to `BackgroundTasks` with a separate session would cut warm hits down to Redis RTT.
- The free-tier Render deployment runs the web service only (no always-on background worker container); `python -m app.worker` is meant to run as a separate container in Docker/Kubernetes or paid Render.
- `pypdf` extracts embedded text layers only; scanned image-only PDFs would need an OCR step in the worker pipeline.
- `benchmarks/golden_corpus.json` (14 docs, 16 queries) works as a regression benchmark, not a substitute for large-scale corpus evaluation.