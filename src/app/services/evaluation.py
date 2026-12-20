import math
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.evaluation import (
    CaseEvalResult,
    EvalQueryCase,
    ModeEvalSummary,
    RetrievalEvalResponse,
)
from app.schemas.search import SearchHit, SearchMode
from app.services.embeddings import GeminiEmbeddingClient
from app.services.retrieval import hybrid_search


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(ordered[lower], 2)
    weight = rank - lower
    interpolated = ordered[lower] * (1.0 - weight) + ordered[upper] * weight
    return round(interpolated, 2)


def evaluate_single_case(
    *,
    query: str,
    hits: Sequence[SearchHit],
    expected_chunk_ids: Sequence[UUID],
    expected_document_ids: Sequence[UUID],
    k: int,
    latency_ms: float,
) -> CaseEvalResult:
    """Computes Hit@K, Recall@K, Reciprocal Rank, and nDCG@K for one ranked result list."""
    top_hits = list(hits[:k])
    target_chunks = set(expected_chunk_ids)
    target_docs = set(expected_document_ids)
    total_targets = len(target_chunks) + len(target_docs)

    matched_targets: set[tuple[str, UUID]] = set()
    first_relevant_rank: int | None = None
    dcg = 0.0

    for rank, hit in enumerate(top_hits, start=1):
        matched_key: tuple[str, UUID] | None = None
        if hit.chunk_id in target_chunks and ("chunk", hit.chunk_id) not in matched_targets:
            matched_key = ("chunk", hit.chunk_id)
        elif hit.document_id in target_docs and ("doc", hit.document_id) not in matched_targets:
            matched_key = ("doc", hit.document_id)

        if matched_key is not None:
            matched_targets.add(matched_key)
            if first_relevant_rank is None:
                first_relevant_rank = rank
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(total_targets, k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))

    hit_at_k = first_relevant_rank is not None
    recall_at_k = (len(matched_targets) / total_targets) if total_targets > 0 else 0.0
    reciprocal_rank = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
    ndcg_at_k = (dcg / idcg) if idcg > 0.0 else 0.0

    return CaseEvalResult(
        query=query,
        hit_at_k=hit_at_k,
        recall_at_k=round(recall_at_k, 6),
        reciprocal_rank=round(reciprocal_rank, 6),
        ndcg_at_k=round(ndcg_at_k, 6),
        first_relevant_rank=first_relevant_rank,
        latency_ms=round(latency_ms, 2),
        retrieved_chunk_ids=[h.chunk_id for h in top_hits],
    )


async def run_retrieval_benchmark(
    session: AsyncSession,
    *,
    embedding_client: GeminiEmbeddingClient,
    request_id: str,
    cases: Sequence[EvalQueryCase],
    top_k: int = 5,
    candidate_limit: int = 30,
    rrf_k: int = 60,
    modes: Sequence[SearchMode] = (SearchMode.VECTOR, SearchMode.KEYWORD, SearchMode.HYBRID),
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> RetrievalEvalResponse:
    """Runs each query case across requested retrieval modes and computes aggregate IR metrics."""
    unique_modes = list(dict.fromkeys(modes))
    summaries: list[ModeEvalSummary] = []
    mrr_by_mode: dict[SearchMode, float] = {}

    for mode in unique_modes:
        case_results: list[CaseEvalResult] = []
        for case in cases:
            hits, latency_ms, _degraded = await hybrid_search(
                session,
                embedding_client=embedding_client,
                query=case.query,
                top_k=top_k,
                candidate_limit=candidate_limit,
                rrf_k=rrf_k,
                mode=mode,
                vector_weight=vector_weight,
                keyword_weight=keyword_weight,
            )
            case_results.append(
                evaluate_single_case(
                    query=case.query,
                    hits=hits,
                    expected_chunk_ids=case.expected_chunk_ids,
                    expected_document_ids=case.expected_document_ids,
                    k=top_k,
                    latency_ms=latency_ms,
                )
            )

        n = len(case_results)
        latencies = [c.latency_ms for c in case_results]
        mean_mrr = round(sum(c.reciprocal_rank for c in case_results) / n, 6)
        mrr_by_mode[mode] = mean_mrr

        summaries.append(
            ModeEvalSummary(
                mode=mode,
                total_queries=n,
                hit_rate_at_k=round(sum(1 for c in case_results if c.hit_at_k) / n, 6),
                mean_recall_at_k=round(sum(c.recall_at_k for c in case_results) / n, 6),
                mrr=mean_mrr,
                mean_ndcg_at_k=round(sum(c.ndcg_at_k for c in case_results) / n, 6),
                avg_latency_ms=round(sum(latencies) / n, 2),
                p95_latency_ms=compute_percentile(latencies, 95.0),
                cases=case_results,
            )
        )

    hybrid_mrr = mrr_by_mode.get(SearchMode.HYBRID)
    vector_mrr = mrr_by_mode.get(SearchMode.VECTOR)
    keyword_mrr = mrr_by_mode.get(SearchMode.KEYWORD)

    return RetrievalEvalResponse(
        request_id=request_id,
        top_k=top_k,
        summaries=summaries,
        hybrid_vs_vector_mrr_delta=(
            round(hybrid_mrr - vector_mrr, 6)
            if hybrid_mrr is not None and vector_mrr is not None
            else None
        ),
        hybrid_vs_keyword_mrr_delta=(
            round(hybrid_mrr - keyword_mrr, 6)
            if hybrid_mrr is not None and keyword_mrr is not None
            else None
        ),
    )
