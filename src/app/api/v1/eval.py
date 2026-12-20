from fastapi import APIRouter, Depends

from app.api.deps import DBSessionDep, EmbeddingClientDep, enforce_rate_limit
from app.core.logging import request_id_ctx
from app.schemas.evaluation import RetrievalEvalRequest, RetrievalEvalResponse
from app.services.evaluation import run_retrieval_benchmark

router = APIRouter(prefix="/eval", tags=["evaluation"])


@router.post(
    "/retrieval",
    response_model=RetrievalEvalResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def evaluate_retrieval(
    payload: RetrievalEvalRequest,
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
) -> RetrievalEvalResponse:
    return await run_retrieval_benchmark(
        db_session,
        embedding_client=embedding_client,
        request_id=request_id_ctx.get(),
        cases=payload.cases,
        top_k=payload.top_k,
        candidate_limit=payload.candidate_limit,
        rrf_k=payload.rrf_k,
        modes=payload.modes,
        vector_weight=payload.vector_weight,
        keyword_weight=payload.keyword_weight,
    )
