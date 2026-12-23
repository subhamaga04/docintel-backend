import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.core.exceptions import AppError
from app.schemas.search import SearchHit
from app.services.llm_client import GeminiClient

logger = logging.getLogger("app.reranker")

RERANK_SYSTEM_INSTRUCTION = (
    "You are a precision search reranker. Score each candidate passage from 0.0 (irrelevant) "
    "to 1.0 (directly answers the query). Prefer exact identifier, error-code, and technical "
    "matches over vague topical overlap. Return JSON matching the provided schema."
)


class RerankItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., ge=1)
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class RerankOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rankings: list[RerankItem] = Field(default_factory=list)


def _truncate(text: str, max_chars: int = 600) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _build_rerank_prompt(query: str, hits: Sequence[SearchHit]) -> str:
    blocks = [
        f"[{idx}] Title: {hit.document_title}\nPassage: {_truncate(hit.content)}"
        for idx, hit in enumerate(hits, start=1)
    ]
    joined = "\n\n".join(blocks)
    return (
        f"Query: {query}\n\n"
        f"Candidates:\n{joined}\n\n"
        "Return a relevance_score in [0.0, 1.0] for every candidate index."
    )


async def rerank_hits(
    *,
    llm_client: GeminiClient,
    query: str,
    hits: Sequence[SearchHit],
    top_k: int,
) -> tuple[list[SearchHit], bool]:
    """Re-scores top RRF hits with Gemini structured output; fails open to RRF on errors."""
    if len(hits) <= 1:
        return list(hits[:top_k]), False

    try:
        parsed, _usage, _timing, _attempts = await llm_client.generate_structured(
            prompt=_build_rerank_prompt(query, hits),
            response_schema=RerankOutput,
            system_instruction=RERANK_SYSTEM_INSTRUCTION,
            temperature=0.0,
            max_tokens=512,
        )
    except AppError as exc:
        logger.warning(
            "rerank_failed_fallback_to_rrf",
            extra={"extra_fields": {"error_code": exc.code, "reason": exc.message}},
        )
        return list(hits[:top_k]), False

    score_by_idx: dict[int, float] = {}
    max_idx = len(hits)
    for item in parsed.rankings:
        if 1 <= item.index <= max_idx and item.index not in score_by_idx:
            score_by_idx[item.index] = round(float(item.relevance_score), 6)

    if not score_by_idx:
        return list(hits[:top_k]), False

    indexed = list(enumerate(hits, start=1))
    indexed.sort(
        key=lambda pair: (
            0 if pair[0] in score_by_idx else 1,
            -(score_by_idx.get(pair[0], -1.0)),
            pair[0],
        )
    )

    reranked = [
        hit.model_copy(update={"rerank_score": score_by_idx.get(idx)})
        for idx, hit in indexed[:top_k]
    ]
    return reranked, True
