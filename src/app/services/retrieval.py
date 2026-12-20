import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document, DocumentChunk
from app.schemas.search import SearchHit, SearchMode
from app.services.embeddings import EmbeddingError, GeminiEmbeddingClient

logger = logging.getLogger("app.retrieval")


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    rank: int
    raw_score: float


def reciprocal_rank_fusion(
    *,
    vector_candidates: Sequence[RankedCandidate],
    keyword_candidates: Sequence[RankedCandidate],
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
    top_k: int = 5,
) -> list[SearchHit]:
    """Fuses dense vector and lexical candidate lists via weighted Reciprocal Rank Fusion."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    merged: dict[uuid.UUID, dict[str, Any]] = {}

    for item in vector_candidates:
        entry = merged.setdefault(
            item.chunk_id,
            {
                "candidate": item,
                "rrf_score": 0.0,
                "vector_rank": None,
                "keyword_rank": None,
                "vector_similarity": None,
                "keyword_score": None,
            },
        )
        entry["rrf_score"] += vector_weight / (rrf_k + item.rank)
        entry["vector_rank"] = item.rank
        entry["vector_similarity"] = round(item.raw_score, 6)

    for item in keyword_candidates:
        entry = merged.setdefault(
            item.chunk_id,
            {
                "candidate": item,
                "rrf_score": 0.0,
                "vector_rank": None,
                "keyword_rank": None,
                "vector_similarity": None,
                "keyword_score": None,
            },
        )
        entry["rrf_score"] += keyword_weight / (rrf_k + item.rank)
        entry["keyword_rank"] = item.rank
        entry["keyword_score"] = round(item.raw_score, 6)

    def _sort_key(entry: dict[str, Any]) -> tuple[float, int, int, str]:
        cand: RankedCandidate = entry["candidate"]
        ranks = [r for r in (entry["vector_rank"], entry["keyword_rank"]) if r is not None]
        best_rank = min(ranks) if ranks else 10**9
        return (-entry["rrf_score"], best_rank, cand.chunk_index, str(cand.chunk_id))

    ranked_entries = sorted(merged.values(), key=_sort_key)[:top_k]

    hits: list[SearchHit] = []
    for entry in ranked_entries:
        cand = entry["candidate"]
        hits.append(
            SearchHit(
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                document_title=cand.document_title,
                chunk_index=cand.chunk_index,
                content=cand.content,
                rrf_score=round(float(entry["rrf_score"]), 8),
                vector_rank=entry["vector_rank"],
                keyword_rank=entry["keyword_rank"],
                vector_similarity=entry["vector_similarity"],
                keyword_score=entry["keyword_score"],
                metadata=dict(cand.metadata or {}),
            )
        )

    return hits


async def search_vector_candidates(
    session: AsyncSession,
    *,
    query_embedding: Sequence[float],
    limit: int,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> list[RankedCandidate]:
    """Fetches top-N dense semantic candidates ordered by pgvector cosine distance."""
    distance_expr = DocumentChunk.embedding.cosine_distance(list(query_embedding))

    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.metadata_json,
            distance_expr.label("distance"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.embedding.is_not(None))
    )

    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(list(document_ids)))

    stmt = stmt.order_by(distance_expr.asc(), DocumentChunk.id.asc()).limit(limit)
    rows = (await session.execute(stmt)).all()

    candidates: list[RankedCandidate] = []
    for idx, row in enumerate(rows, start=1):
        similarity = max(0.0, min(1.0, 1.0 - float(row.distance)))
        candidates.append(
            RankedCandidate(
                chunk_id=row.id,
                document_id=row.document_id,
                document_title=row.title,
                chunk_index=row.chunk_index,
                content=row.content,
                metadata=dict(row.metadata_json or {}),
                rank=idx,
                raw_score=similarity,
            )
        )
    return candidates


async def search_keyword_candidates(
    session: AsyncSession,
    *,
    query: str,
    limit: int,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> list[RankedCandidate]:
    """Fetches top-N lexical candidates using GIN-indexed websearch_to_tsquery + ts_rank_cd."""
    ts_query = func.websearch_to_tsquery("english", query)
    rank_expr = func.ts_rank_cd(DocumentChunk.search_tsv, ts_query)

    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.metadata_json,
            rank_expr.label("keyword_score"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.search_tsv.is_not(None),
            DocumentChunk.search_tsv.op("@@")(ts_query),
        )
    )

    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(list(document_ids)))

    stmt = stmt.order_by(rank_expr.desc(), DocumentChunk.id.asc()).limit(limit)
    rows = (await session.execute(stmt)).all()

    candidates: list[RankedCandidate] = []
    for idx, row in enumerate(rows, start=1):
        candidates.append(
            RankedCandidate(
                chunk_id=row.id,
                document_id=row.document_id,
                document_title=row.title,
                chunk_index=row.chunk_index,
                content=row.content,
                metadata=dict(row.metadata_json or {}),
                rank=idx,
                raw_score=float(row.keyword_score),
            )
        )
    return candidates


async def hybrid_search(
    session: AsyncSession,
    *,
    embedding_client: GeminiEmbeddingClient,
    query: str,
    top_k: int = 5,
    candidate_limit: int = 30,
    rrf_k: int = 60,
    mode: SearchMode = SearchMode.HYBRID,
    document_ids: Sequence[uuid.UUID] | None = None,
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> tuple[list[SearchHit], float, bool]:
    """Executes dense vector, keyword, or RRF-fused hybrid retrieval with latency tracking."""
    start_time = time.perf_counter()
    degraded_to_keyword = False

    vector_candidates: list[RankedCandidate] = []
    keyword_candidates: list[RankedCandidate] = []

    effective_vector_weight = vector_weight if mode != SearchMode.KEYWORD else 0.0
    effective_keyword_weight = keyword_weight if mode != SearchMode.VECTOR else 0.0

    if mode in (SearchMode.HYBRID, SearchMode.VECTOR) and effective_vector_weight > 0.0:
        try:
            query_vector = await embedding_client.embed_query(query)
            vector_candidates = await search_vector_candidates(
                session,
                query_embedding=query_vector,
                limit=candidate_limit,
                document_ids=document_ids,
            )
        except EmbeddingError as exc:
            if mode == SearchMode.VECTOR:
                raise
            degraded_to_keyword = True
            logger.warning(
                "hybrid_search_degraded_to_keyword",
                extra={"error_code": exc.code, "reason": exc.message},
            )

    if mode in (SearchMode.HYBRID, SearchMode.KEYWORD) and (
        effective_keyword_weight > 0.0 or degraded_to_keyword
    ):
        keyword_candidates = await search_keyword_candidates(
            session,
            query=query,
            limit=candidate_limit,
            document_ids=document_ids,
        )

    hits = reciprocal_rank_fusion(
        vector_candidates=vector_candidates,
        keyword_candidates=keyword_candidates,
        rrf_k=rrf_k,
        vector_weight=effective_vector_weight,
        keyword_weight=1.0 if degraded_to_keyword else effective_keyword_weight,
        top_k=top_k,
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return hits, elapsed_ms, degraded_to_keyword
