# docintel-backend

[![CI](https://github.com/subhamaga04/docintel-backend/actions/workflows/ci.yml/badge.svg)](https://github.com/subhamaga04/docintel-backend/actions/workflows/ci.yml)

Production-oriented asynchronous FastAPI backend for **Document Intelligence, Structured Extraction, and Semantic RAG**, powered by PostgreSQL (`pgvector`), Redis, and the Gemini API.

## Architecture

```text
Client ──► FastAPI (ASGI / Lifespan-managed Pools)
             ├── Middleware: X-Request-ID propagation + structured JSON logs
             ├── Auth & Guardrails: Constant-time X-API-Key + Atomic Redis Lua rate limiter
             ├── Response Cache: Deterministic SHA-256 keys (temperature == 0.0, fail-open)
             ├── LLM Client: Pooled httpx.AsyncClient + Tenacity exponential backoff + SSE
             └── Persistence: Async SQLAlchemy 2.0 + asyncpg + pgvector + Alembic
```

## Core Engineering Highlights

* **Zero Per-Request Pool Churn:** Shared `httpx.AsyncClient`, SQLAlchemy `AsyncEngine`, and `redis.asyncio.Redis` pools are created once inside FastAPI `lifespan` and closed cleanly on shutdown.
* **Resilient LLM Execution:** Exponential backoff with jitter (`tenacity`) on transient `429`/`5xx`/timeouts, fail-fast on `4xx`, and Server-Sent Events (`text/event-stream`) with TTFT tracking and client disconnect handling.
* **Strict Structured Extraction:** Constrained JSON Schema decoding validated by Pydantic v2 (`extra="forbid"`), rejecting hallucinated enums or blank fields with typed `502 STRUCTURED_OUTPUT_ERROR`.
* **Asymmetric Failure Tolerance:** PostgreSQL is treated as the strict system of record (`/readyz` returns `503` on DB failure), while Redis caching, rate limiting, and telemetry logging fail open so transient cache outages never take down inference.
* **Atomic Distributed Rate Limiting:** Single-RTT Redis Lua script enforces per-client fixed-window limits (keyed by hashed `X-API-Key` or proxy-aware client IP) and emits standard `X-RateLimit-*` and `Retry-After` headers.
* **Offline Contract & Chaos Testing:** Full `pytest-asyncio` suite runs offline in seconds via `httpx.MockTransport` and fake DB/Redis transports.

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/healthz` | Liveness probe (always bypasses auth for container orchestrators) |
| `GET` | `/api/v1/readyz` | Readiness probe (`SELECT 1` strict DB check + fail-open Redis `PING`) |
| `POST` | `/api/v1/generate` | Text generation with optional deterministic caching (`X-Cache`) |
| `POST` | `/api/v1/generate/stream` | Token-by-token SSE streaming with TTFT + latency telemetry |
| `POST` | `/api/v1/extract` | Constrained-schema document extraction with retry count and USD cost |
| `GET` | `/api/v1/telemetry/summary` | Aggregated request volume, token usage, cost, and weighted latency |

## Quickstart (Local with `uv`)

```bash
git clone [https://github.com/subhamaga04/docintel-backend.git](https://github.com/subhamaga04/docintel-backend.git)
cd docintel-backend

cp .env.example .env
# Add your GEMINI_API_KEY (DATABASE_URL and REDIS_URL are optional for local dev)

uv sync --frozen
uv run alembic upgrade head   # when DATABASE_URL is configured
uv run uvicorn app.main:create_app --factory --app-dir src --reload
```

Run formatting, linting, and tests:

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run pytest -v
```

## Quickstart (Docker Compose)

```bash
cp .env.example .env
# Set GEMINI_API_KEY inside .env
docker compose up --build
```