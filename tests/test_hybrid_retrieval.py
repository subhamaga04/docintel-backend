import math
import uuid

import pytest
from pydantic import ValidationError

from app.schemas.search import SearchMode, SearchRequest
from app.services.embeddings import EmbeddingError
from app.services.retrieval import (
    RankedCandidate,
    hybrid_search,
    reciprocal_rank_fusion,
)


def _cand(
    chunk_id: uuid.UUID,
    *,
    rank: int,
    raw_score: float,
    chunk_index: int = 0,
    content: str = "sample chunk",
) -> RankedCandidate:
    return RankedCandidate(
        chunk_id=chunk_id,
        document_id=uuid.uuid4(),
        document_title="Architecture Spec",
        chunk_index=chunk_index,
        content=content,
        metadata={"token_count": 12},
        rank=rank,
        raw_score=raw_score,
    )


def test_rrf_boosts_dual_list_hits_and_breaks_ties_deterministically() -> None:
    c_both = uuid.UUID("00000000-0000-0000-0000-000000000001")
    c_vec_only = uuid.UUID("00000000-0000-0000-0000-000000000002")
    c_kw_only = uuid.UUID("00000000-0000-0000-0000-000000000003")

    vector_list = [
        _cand(c_vec_only, rank=1, raw_score=0.92, chunk_index=0),
        _cand(c_both, rank=2, raw_score=0.88, chunk_index=1),
    ]
    keyword_list = [
        _cand(c_kw_only, rank=1, raw_score=0.75, chunk_index=2),
        _cand(c_both, rank=3, raw_score=0.51, chunk_index=1),
    ]

    hits = reciprocal_rank_fusion(
        vector_candidates=vector_list,
        keyword_candidates=keyword_list,
        rrf_k=60,
        top_k=3,
    )

    assert [h.chunk_id for h in hits] == [c_both, c_vec_only, c_kw_only]
    expected_both = (1.0 / 62.0) + (1.0 / 63.0)
    assert math.isclose(hits[0].rrf_score, expected_both, rel_tol=1e-7)
    assert hits[0].vector_rank == 2
    assert hits[0].keyword_rank == 3
    assert hits[1].rrf_score == hits[2].rrf_score
    assert hits[1].chunk_index < hits[2].chunk_index


async def test_hybrid_search_fuses_vector_and_keyword_pathways(monkeypatch) -> None:
    shared_id = uuid.uuid4()
    kw_only_id = uuid.uuid4()

    class StubEmbedder:
        async def embed_query(self, query: str) -> list[float]:
            assert query == "pgvector HNSW ERR_409"
            return [0.6, 0.8]

    async def fake_vector(_session, *, query_embedding, limit, document_ids=None):
        assert query_embedding == [0.6, 0.8]
        return [_cand(shared_id, rank=1, raw_score=0.91, content="HNSW vector index")]

    async def fake_keyword(_session, *, query, limit, document_ids=None):
        return [
            _cand(kw_only_id, rank=1, raw_score=0.84, content="Exact code ERR_409"),
            _cand(shared_id, rank=2, raw_score=0.40, content="HNSW vector index"),
        ]

    monkeypatch.setattr("app.services.retrieval.search_vector_candidates", fake_vector)
    monkeypatch.setattr("app.services.retrieval.search_keyword_candidates", fake_keyword)

    hits, latency_ms, degraded = await hybrid_search(
        session=object(),  # type: ignore[arg-type]
        embedding_client=StubEmbedder(),  # type: ignore[arg-type]
        query="pgvector HNSW ERR_409",
        top_k=2,
    )

    assert degraded is False
    assert latency_ms >= 0.0
    assert [h.chunk_id for h in hits] == [shared_id, kw_only_id]


async def test_hybrid_search_degrades_to_keyword_on_embedding_error(monkeypatch) -> None:
    kw_id = uuid.uuid4()

    class FailingEmbedder:
        async def embed_query(self, _query: str) -> list[float]:
            raise EmbeddingError("Gemini embedding timeout", retryable=True)

    async def fake_keyword(_session, *, query, limit, document_ids=None):
        return [_cand(kw_id, rank=1, raw_score=0.65, content="Fallback lexical match")]

    monkeypatch.setattr("app.services.retrieval.search_keyword_candidates", fake_keyword)

    hits, _latency, degraded = await hybrid_search(
        session=object(),  # type: ignore[arg-type]
        embedding_client=FailingEmbedder(),  # type: ignore[arg-type]
        query="timeout fallback",
        mode=SearchMode.HYBRID,
    )

    assert degraded is True
    assert len(hits) == 1
    assert hits[0].chunk_id == kw_id
    assert hits[0].vector_rank is None
    assert hits[0].keyword_rank == 1

    with pytest.raises(EmbeddingError):
        await hybrid_search(
            session=object(),  # type: ignore[arg-type]
            embedding_client=FailingEmbedder(),  # type: ignore[arg-type]
            query="strict vector",
            mode=SearchMode.VECTOR,
        )


def test_search_request_rejects_blank_query_and_zero_weights() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="   ")

    with pytest.raises(ValidationError, match="At least one of vector_weight or keyword_weight"):
        SearchRequest(query="valid query", vector_weight=0.0, keyword_weight=0.0)
