import uuid
from types import SimpleNamespace

import httpx

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app
from app.schemas.search import SearchHit, SearchMode


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="test-gemini-api-key-12345",
        database_url=None,
        redis_url=None,
        api_keys="",
    )


async def _dummy_db_session():
    yield SimpleNamespace()


async def test_search_endpoint_returns_fused_hits_and_forwards_parameters(monkeypatch) -> None:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()

    async def fake_hybrid_search(
        _session,
        *,
        embedding_client,
        query,
        top_k,
        candidate_limit,
        rrf_k,
        mode,
        document_ids,
        vector_weight,
        keyword_weight,
        rerank,
        rerank_candidates,
        llm_client,
    ):
        assert embedding_client is not None
        assert query == "pgvector HNSW cosine distance"
        assert top_k == 3
        assert candidate_limit == 20
        assert rrf_k == 50
        assert mode == SearchMode.HYBRID
        assert document_ids == [doc_id]
        assert vector_weight == 1.5
        assert keyword_weight == 1.0
        assert rerank is False
        assert rerank_candidates == 15
        assert llm_client is not None

        hit = SearchHit(
            chunk_id=chunk_id,
            document_id=doc_id,
            document_title="Vector Indexing Guide",
            chunk_index=0,
            content="HNSW uses multi-layer proximity graphs for cosine distance.",
            rrf_score=0.04901961,
            vector_rank=1,
            keyword_rank=2,
            vector_similarity=0.934,
            keyword_score=0.412,
            metadata={"token_count": 11},
        )
        return [hit], 8.45, False

    monkeypatch.setattr("app.api.v1.search.hybrid_search", fake_hybrid_search)

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/search",
                json={
                    "query": "pgvector HNSW cosine distance",
                    "top_k": 3,
                    "candidate_limit": 20,
                    "rrf_k": 50,
                    "mode": "hybrid",
                    "document_ids": [str(doc_id)],
                    "vector_weight": 1.5,
                    "keyword_weight": 1.0,
                },
            )

    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    body = res.json()
    assert body["total_hits"] == 1
    assert body["degraded_to_keyword"] is False
    assert body["latency_ms"] == 8.45
    assert body["hits"][0]["chunk_id"] == str(chunk_id)
    assert body["hits"][0]["vector_rank"] == 1
    assert body["hits"][0]["keyword_rank"] == 2


async def test_search_endpoint_surfaces_keyword_degradation_flag(monkeypatch) -> None:
    async def fake_hybrid_search(_session, **_kwargs):
        return [], 3.1, True

    monkeypatch.setattr("app.api.v1.search.hybrid_search", fake_hybrid_search)

    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post("/api/v1/search", json={"query": "fallback check"})

    assert res.status_code == 200
    body = res.json()
    assert body["total_hits"] == 0
    assert body["degraded_to_keyword"] is True


async def test_search_endpoint_rejects_invalid_payloads() -> None:
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    app.dependency_overrides[get_db_session] = _dummy_db_session

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_blank = await client.post("/api/v1/search", json={"query": "   "})
            r_zero = await client.post(
                "/api/v1/search",
                json={"query": "valid", "vector_weight": 0.0, "keyword_weight": 0.0},
            )
            r_extra = await client.post(
                "/api/v1/search",
                json={"query": "valid", "unexpected": True},
            )

    assert r_blank.status_code == 422
    assert r_zero.status_code == 422
    assert r_extra.status_code == 422


async def test_search_endpoint_returns_503_when_db_unconfigured() -> None:
    app = create_app(
        settings=_settings(),
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post("/api/v1/search", json={"query": "no db"})

    assert res.status_code == 503
    assert res.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
