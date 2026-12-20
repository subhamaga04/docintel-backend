import math
import uuid
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app
from app.schemas.evaluation import EvalQueryCase
from app.schemas.search import SearchHit, SearchMode
from app.services.evaluation import evaluate_single_case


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


def _hit(chunk_id: uuid.UUID, doc_id: uuid.UUID | None = None) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=doc_id or uuid.uuid4(),
        document_title="Doc",
        chunk_index=0,
        content="Chunk body",
        rrf_score=0.03,
    )


def test_evaluate_single_case_computes_mrr_recall_and_ndcg() -> None:
    c1, c2, c3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    res = evaluate_single_case(
        query="how does RRF work?",
        hits=[_hit(c1), _hit(c2), _hit(c3)],
        expected_chunk_ids=[c2, c3],
        expected_document_ids=[],
        k=3,
        latency_ms=12.4,
    )

    assert res.hit_at_k is True
    assert res.first_relevant_rank == 2
    assert res.reciprocal_rank == 0.5
    assert res.recall_at_k == 1.0
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(res.ndcg_at_k, expected_dcg / expected_idcg, rel_tol=1e-6)


def test_eval_case_requires_at_least_one_ground_truth_id() -> None:
    with pytest.raises(ValidationError, match="expected_chunk_ids or expected_document_ids"):
        EvalQueryCase(query="missing targets")


async def test_eval_endpoint_compares_modes_and_computes_mrr_deltas(monkeypatch) -> None:
    target_chunk = uuid.uuid4()
    noise_chunk = uuid.uuid4()

    async def fake_hybrid_search(_session, *, mode, **_kwargs):
        if mode == SearchMode.HYBRID:
            return [_hit(target_chunk)], 9.0, False
        if mode == SearchMode.VECTOR:
            return [_hit(noise_chunk), _hit(target_chunk)], 7.0, False
        return [_hit(noise_chunk)], 3.0, False

    monkeypatch.setattr("app.services.evaluation.hybrid_search", fake_hybrid_search)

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
                "/api/v1/eval/retrieval",
                json={
                    "top_k": 3,
                    "cases": [
                        {
                            "query": "ERR_409 HNSW tuning",
                            "expected_chunk_ids": [str(target_chunk)],
                        }
                    ],
                },
            )

    assert res.status_code == 200
    body = res.json()
    assert body["hybrid_vs_vector_mrr_delta"] == 0.5
    assert body["hybrid_vs_keyword_mrr_delta"] == 1.0
    assert len(body["summaries"]) == 3
