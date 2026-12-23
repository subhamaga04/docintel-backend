import json
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
from sqlalchemy.exc import SQLAlchemyError

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app
from app.schemas.search import SearchHit
from app.services.llm_client import GeminiClient
from app.services.reranker import rerank_hits
from app.services.retrieval import (
    build_relaxed_or_query,
    search_keyword_candidates,
    search_vector_candidates,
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


def _hit(title: str, content: str, rrf: float = 0.03) -> SearchHit:
    return SearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title=title,
        chunk_index=0,
        content=content,
        rrf_score=rrf,
    )


def _row(chunk_id: uuid.UUID, title: str, score: float, *, is_distance: bool = False):
    data = {
        "id": chunk_id,
        "document_id": uuid.uuid4(),
        "title": title,
        "chunk_index": 0,
        "content": f"Content for {title}",
        "metadata_json": {},
    }
    if is_distance:
        data["distance"] = score
    else:
        data["keyword_score"] = score
    return SimpleNamespace(**data)


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


def test_build_relaxed_or_query_dedupes_and_skips_single_token() -> None:
    assert build_relaxed_or_query("INC-73904") is None
    assert build_relaxed_or_query("or OR") is None
    relaxed = build_relaxed_or_query("Why does INC-73904 fail OR stall on INC-73904?")
    assert relaxed == "Why OR does OR INC-73904 OR fail OR stall OR on"


async def test_keyword_search_falls_back_to_or_query_preserving_strict_rank(monkeypatch) -> None:
    strict_id = uuid.uuid4()
    relaxed_id = uuid.uuid4()
    seen_queries: list[str] = []

    async def fake_run_keyword_query(
        _session,
        *,
        query_text: str,
        limit: int,
        document_ids=None,
        exclude_chunk_ids=None,
    ):
        seen_queries.append(query_text)
        if len(seen_queries) == 1:
            return [_row(strict_id, "Exact Doc", 0.9)]
        assert exclude_chunk_ids == [strict_id]
        assert limit == 2
        return [_row(relaxed_id, "Relaxed Doc", 0.4)]

    monkeypatch.setattr("app.services.retrieval._run_keyword_query", fake_run_keyword_query)

    results = await search_keyword_candidates(
        SimpleNamespace(),  # type: ignore[arg-type]
        query="pgvector iterative scan filter",
        limit=3,
    )

    assert len(seen_queries) == 2
    assert " OR " in seen_queries[1]
    assert [r.chunk_id for r in results] == [strict_id, relaxed_id]
    assert [r.rank for r in results] == [1, 2]


async def test_filtered_vector_search_sets_iterative_scan_and_resorts_by_distance() -> None:
    far_id = uuid.uuid4()
    near_id = uuid.uuid4()
    executed_sql: list[str] = []

    class _FakeSession:
        @asynccontextmanager
        async def begin_nested(self):
            yield

        async def execute(self, stmt):
            sql_text = str(stmt)
            executed_sql.append(sql_text)
            if "hnsw.iterative_scan" in sql_text:
                return _FakeResult([])
            # Simulate relaxed_order returning rows slightly out of exact distance order
            return _FakeResult(
                [
                    _row(far_id, "Far", 0.35, is_distance=True),
                    _row(near_id, "Near", 0.12, is_distance=True),
                ]
            )

    results = await search_vector_candidates(
        _FakeSession(),  # type: ignore[arg-type]
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
        document_ids=[uuid.uuid4()],
    )

    assert any("SET LOCAL hnsw.iterative_scan = 'relaxed_order'" in s for s in executed_sql)
    assert [r.chunk_id for r in results] == [near_id, far_id]
    assert results[0].raw_score > results[1].raw_score


async def test_filtered_vector_search_survives_older_pgvector_without_iterative_scan() -> None:
    target_id = uuid.uuid4()

    class _LegacyPgSession:
        @asynccontextmanager
        async def begin_nested(self):
            yield

        async def execute(self, stmt):
            if "hnsw.iterative_scan" in str(stmt):
                raise SQLAlchemyError('unrecognized configuration parameter "hnsw.iterative_scan"')
            return _FakeResult([_row(target_id, "Match", 0.15, is_distance=True)])

    results = await search_vector_candidates(
        _LegacyPgSession(),  # type: ignore[arg-type]
        query_embedding=[0.1, 0.2],
        limit=5,
        document_ids=[uuid.uuid4()],
    )

    assert len(results) == 1
    assert results[0].chunk_id == target_id


async def test_rerank_hits_reorders_and_fails_open_on_upstream_error() -> None:
    h1 = _hit("Distractor", "Generic checkout database timeout.")
    h2 = _hit("Exact Match", "Incident INC-73904 set PG_TX_IDLE_CAP=45s.")

    def ok_handler(_req: httpx.Request) -> httpx.Response:
        body = json.dumps(
            {
                "rankings": [
                    {"index": 1, "relevance_score": 0.2},
                    {"index": 2, "relevance_score": 0.95},
                ]
            }
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": body}]}}]},
        )

    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        transport=httpx.MockTransport(ok_handler),
    ) as http_client:
        llm = GeminiClient(http_client, _settings())
        reranked, applied = await rerank_hits(
            llm_client=llm, query="INC-73904", hits=[h1, h2], top_k=2
        )

    assert applied is True
    assert [h.chunk_id for h in reranked] == [h2.chunk_id, h1.chunk_id]
    assert reranked[0].rerank_score == 0.95

    def fail_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream down")

    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        transport=httpx.MockTransport(fail_handler),
    ) as http_client:
        llm = GeminiClient(http_client, _settings())
        fallback, applied = await rerank_hits(
            llm_client=llm, query="INC-73904", hits=[h1, h2], top_k=2
        )

    assert applied is False
    assert [h.chunk_id for h in fallback] == [h1.chunk_id, h2.chunk_id]


async def test_search_endpoint_applies_optional_reranking(monkeypatch) -> None:
    h1 = _hit("First RRF", "General pool overview", rrf=0.033)
    h2 = _hit("Second RRF", "Exact INC-96410 runbook", rrf=0.031)

    async def fake_vector(_session, **_kwargs):
        return []

    async def fake_keyword(_session, **_kwargs):
        from app.services.retrieval import RankedCandidate

        return [
            RankedCandidate(
                chunk_id=h1.chunk_id,
                document_id=h1.document_id,
                document_title=h1.document_title,
                chunk_index=0,
                content=h1.content,
                metadata={},
                rank=1,
                raw_score=0.8,
            ),
            RankedCandidate(
                chunk_id=h2.chunk_id,
                document_id=h2.document_id,
                document_title=h2.document_title,
                chunk_index=0,
                content=h2.content,
                metadata={},
                rank=2,
                raw_score=0.7,
            ),
        ]

    monkeypatch.setattr("app.services.retrieval.search_vector_candidates", fake_vector)
    monkeypatch.setattr("app.services.retrieval.search_keyword_candidates", fake_keyword)

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith(":generateContent")
        body = json.dumps(
            {
                "rankings": [
                    {"index": 1, "relevance_score": 0.15},
                    {"index": 2, "relevance_score": 0.98},
                ]
            }
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": body}]}}]},
        )

    class _DummySession:
        async def rollback(self) -> None:
            return None

    async def _dummy_db():
        yield _DummySession()

    app = create_app(settings=_settings(), http_transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_db_session] = _dummy_db

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            res = await client.post(
                "/api/v1/search",
                json={"query": "INC-96410", "mode": "keyword", "top_k": 2, "rerank": True},
            )

    assert res.status_code == 200
    data = res.json()
    assert data["reranked"] is True
    assert data["hits"][0]["chunk_id"] == str(h2.chunk_id)
    assert data["hits"][0]["rerank_score"] == 0.98
