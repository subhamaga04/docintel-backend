import json
import uuid

import httpx

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app
from app.schemas.search import SearchHit
from app.services.rag import (
    ABSTENTION_TEXT,
    build_context_and_citations,
    extract_cited_indices,
)


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="test-gemini-api-key-12345",
        database_url=None,
        redis_url=None,
        api_keys="",
        llm_retry_min_wait_s=0.0,
        llm_retry_max_wait_s=0.0,
        llm_retry_jitter_s=0.0,
    )


class _DummySession:
    def add(self, _obj) -> None:
        return None

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None


async def _dummy_db_session():
    yield _DummySession()


def _hit(title: str, content: str, idx: int) -> SearchHit:
    return SearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title=title,
        chunk_index=idx,
        content=content,
        rrf_score=0.032,
        vector_rank=idx + 1,
        keyword_rank=idx + 1,
    )


def test_build_context_and_extract_citations() -> None:
    hits = [
        _hit("Spec A", "HNSW uses multi-layer proximity graphs.", 0),
        _hit("Spec B", "RRF merges vector and lexical ranks cleanly.", 1),
    ]
    context, citations = build_context_and_citations(hits, max_context_chars=1000)

    assert "[1] Source: Spec A (chunk 0)" in context
    assert "[2] Source: Spec B (chunk 1)" in context
    assert len(citations) == 2
    assert extract_cited_indices("Uses [2], then [1], repeats [2], ignores [99].", max_index=2) == [
        2,
        1,
    ]


async def test_query_abstains_without_calling_llm_when_no_hits_found(monkeypatch) -> None:
    llm_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        return httpx.Response(200)

    async def fake_hybrid_search(_session, **_kwargs):
        return [], 4.2, False

    monkeypatch.setattr("app.services.rag.hybrid_search", fake_hybrid_search)

    app = create_app(settings=_settings(), http_transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post("/api/v1/query", json={"question": "Unknown fact?"})

    assert res.status_code == 200
    assert llm_calls == 0
    body = res.json()
    assert body["abstained"] is True
    assert body["answer"] == ABSTENTION_TEXT
    assert body["citations"] == []
    assert body["usage"]["total_tokens"] == 0


async def test_query_grounded_happy_path_returns_citations_and_telemetry(monkeypatch) -> None:
    hits = [
        _hit("DB Guide", "PostgreSQL pgvector uses HNSW for cosine ANN search.", 0),
        _hit("Search Guide", "Reciprocal Rank Fusion combines dense and keyword ranks.", 1),
    ]

    async def fake_hybrid_search(_session, **_kwargs):
        return hits, 7.5, False

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":generateContent")
        body = json.loads(request.content.decode("utf-8"))
        assert "[1] Source: DB Guide" in body["contents"][0]["parts"][0]["text"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "pgvector handles cosine search via HNSW [1] "
                                        "and RRF fuses ranks [2]."
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 140,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 160,
                },
            },
        )

    monkeypatch.setattr("app.services.rag.hybrid_search", fake_hybrid_search)

    app = create_app(settings=_settings(), http_transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/query",
                json={"question": "How does hybrid search work?"},
            )

    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    body = res.json()
    assert body["abstained"] is False
    assert body["cited_indices"] == [1, 2]
    assert len(body["citations"]) == 2
    assert body["usage"]["total_tokens"] == 160


async def test_query_stream_emits_citations_tokens_and_done_sse_events(monkeypatch) -> None:
    hits = [_hit("Redis Spec", "Lua scripts make rate limiting atomic.", 0)]

    async def fake_hybrid_search(_session, **_kwargs):
        return hits, 5.1, False

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":streamGenerateContent")
        sse_body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Lua scripts enforce "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"atomic rate limits [1]."}]}}],'
            '"usageMetadata":{"promptTokenCount":80,"candidatesTokenCount":10,"totalTokenCount":90}}\n\n'
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    monkeypatch.setattr("app.services.rag.hybrid_search", fake_hybrid_search)

    app = create_app(settings=_settings(), http_transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/query/stream",
                json={"question": "Why use Lua in Redis?"},
            )

    assert res.status_code == 200
    assert res.headers["x-accel-buffering"] == "no"

    events: list[tuple[str, dict]] = []
    for block in res.text.strip().split("\n\n"):
        lines = block.splitlines()
        ev_type = lines[0].removeprefix("event: ").strip()
        ev_data = json.loads(lines[1].removeprefix("data: ").strip())
        events.append((ev_type, ev_data))

    assert events[0][0] == "citations"
    assert len(events[0][1]["citations"]) == 1
    assert [e[0] for e in events[1:-1]] == ["token", "token"]
    assert events[-1][0] == "done"
    assert events[-1][1]["abstained"] is False
    assert events[-1][1]["cited_indices"] == [1]
    assert events[-1][1]["usage"]["total_tokens"] == 90


async def test_query_returns_503_when_db_unconfigured() -> None:
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post("/api/v1/query", json={"question": "No DB"})

    assert res.status_code == 503
    assert res.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
