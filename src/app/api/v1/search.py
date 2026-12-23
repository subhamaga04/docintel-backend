from fastapi import APIRouter, Depends

from app.api.deps import DBSessionDep, EmbeddingClientDep, LLMClientDep, enforce_rate_limit
from app.core.logging import request_id_ctx
from app.schemas.search import SearchRequest, SearchResponse
from app.services.retrieval import hybrid_search

router = APIRouter(prefix="/search", tags=["search"])


@router.post(
    "",
    response_model=SearchResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def search_documents(
    payload: SearchRequest,
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
    llm_client: LLMClientDep,
) -> SearchResponse:
    hits, latency_ms, degraded_to_keyword = await hybrid_search(
        db_session,
        embedding_client=embedding_client,
        query=payload.query,
        top_k=payload.top_k,
        candidate_limit=payload.candidate_limit,
        rrf_k=payload.rrf_k,
        mode=payload.mode,
        document_ids=payload.document_ids,
        vector_weight=payload.vector_weight,
        keyword_weight=payload.keyword_weight,
        rerank=payload.rerank,
        rerank_candidates=payload.rerank_candidates,
        llm_client=llm_client,
    )
    return SearchResponse(
        request_id=request_id_ctx.get(),
        query=payload.query,
        mode=payload.mode,
        total_hits=len(hits),
        latency_ms=latency_ms,
        degraded_to_keyword=degraded_to_keyword,
        reranked=payload.rerank and any(h.rerank_score is not None for h in hits),
        hits=hits,
    )
