import re
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.common import TimingMetrics, UsageMetrics
from app.schemas.generation import GenerateRequest
from app.schemas.query import Citation, QueryRequest, QueryResponse
from app.schemas.search import SearchHit
from app.services.embeddings import GeminiEmbeddingClient
from app.services.llm_client import GeminiClient
from app.services.retrieval import hybrid_search

ABSTENTION_TEXT = "I cannot answer this question based on the available documents."

RAG_SYSTEM_INSTRUCTION = (
    "You are a grounded document intelligence assistant. "
    "Answer the user's question using ONLY the numbered evidence blocks provided. "
    "Cite supporting evidence inline using bracketed numbers like [1] or [2]. "
    "Never invent facts, external knowledge, or citation numbers outside the provided list. "
    "If the evidence does not contain enough information to answer, "
    f"reply with exactly: {ABSTENTION_TEXT}"
)

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _make_snippet(text: str, max_chars: int = 240) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def build_context_and_citations(
    hits: Sequence[SearchHit],
    *,
    max_context_chars: int = 3200,
) -> tuple[str, list[Citation]]:
    """Packs ranked retrieval hits into numbered evidence blocks within a character budget."""
    blocks: list[str] = []
    citations: list[Citation] = []
    used_chars = 0

    for idx, hit in enumerate(hits, start=1):
        header = f"[{idx}] Source: {hit.document_title} (chunk {hit.chunk_index})"
        body = hit.content.strip()
        block = f"{header}\n{body}"

        if blocks and used_chars + len(block) + 2 > max_context_chars:
            break

        if not blocks and len(block) > max_context_chars:
            allowed_body = max(50, max_context_chars - len(header) - 1)
            block = f"{header}\n{body[:allowed_body]}"

        blocks.append(block)
        used_chars += len(block) + 2
        citations.append(
            Citation(
                index=idx,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                chunk_index=hit.chunk_index,
                snippet=_make_snippet(body),
                rrf_score=hit.rrf_score,
                vector_rank=hit.vector_rank,
                keyword_rank=hit.keyword_rank,
            )
        )

    return "\n\n".join(blocks), citations


def build_rag_prompt(*, question: str, context_block: str) -> str:
    return (
        "Evidence:\n"
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely with inline [n] citations:"
    )


def extract_cited_indices(answer_text: str, *, max_index: int) -> list[int]:
    """Returns unique, valid 1-based citation numbers referenced in order of appearance."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_PATTERN.findall(answer_text):
        num = int(match)
        if 1 <= num <= max_index and num not in seen:
            seen.add(num)
            ordered.append(num)
    return ordered


def detect_abstention(answer_text: str, cited_indices: Sequence[int]) -> bool:
    normalized = " ".join(answer_text.strip().lower().split())
    if ABSTENTION_TEXT.lower() in normalized:
        return True
    return normalized.startswith("i cannot answer") and len(cited_indices) == 0


async def retrieve_rag_context(
    session: AsyncSession,
    *,
    embedding_client: GeminiEmbeddingClient,
    payload: QueryRequest,
) -> tuple[str, list[Citation], float, bool]:
    """Runs hybrid retrieval, releases the DB read transaction, and packs numbered evidence."""
    hits, retrieval_latency_ms, degraded_to_keyword = await hybrid_search(
        session,
        embedding_client=embedding_client,
        query=payload.question,
        top_k=payload.top_k,
        candidate_limit=payload.candidate_limit,
        rrf_k=payload.rrf_k,
        mode=payload.mode,
        document_ids=payload.document_ids,
        vector_weight=payload.vector_weight,
        keyword_weight=payload.keyword_weight,
    )

    # Release the read transaction before external LLM HTTP I/O to avoid idle-in-transaction locks.
    await session.rollback()

    context_block, citations = build_context_and_citations(
        hits,
        max_context_chars=payload.max_context_chars,
    )
    return context_block, citations, retrieval_latency_ms, degraded_to_keyword


async def answer_query(
    session: AsyncSession,
    *,
    embedding_client: GeminiEmbeddingClient,
    llm_client: GeminiClient,
    model_name: str,
    request_id: str,
    payload: QueryRequest,
) -> QueryResponse:
    """Executes end-to-end grounded RAG Q&A with strict abstention and inline citation tracking."""
    context_block, citations, retrieval_latency_ms, degraded = await retrieve_rag_context(
        session,
        embedding_client=embedding_client,
        payload=payload,
    )

    if not citations:
        return QueryResponse(
            request_id=request_id,
            model=model_name,
            question=payload.question,
            answer=ABSTENTION_TEXT,
            abstained=True,
            mode=payload.mode,
            degraded_to_keyword=degraded,
            citations=[],
            cited_indices=[],
            retrieval_latency_ms=retrieval_latency_ms,
            usage=UsageMetrics(),
            timing=TimingMetrics(latency_ms=retrieval_latency_ms),
        )

    gen_req = GenerateRequest(
        prompt=build_rag_prompt(question=payload.question, context_block=context_block),
        system_instruction=RAG_SYSTEM_INSTRUCTION,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    gen_res = await llm_client.generate(gen_req)

    cited_indices = extract_cited_indices(gen_res.text, max_index=len(citations))
    abstained = detect_abstention(gen_res.text, cited_indices)

    return QueryResponse(
        request_id=request_id,
        model=gen_res.model,
        question=payload.question,
        answer=gen_res.text,
        abstained=abstained,
        mode=payload.mode,
        degraded_to_keyword=degraded,
        citations=citations,
        cited_indices=cited_indices,
        retrieval_latency_ms=retrieval_latency_ms,
        usage=gen_res.usage,
        timing=TimingMetrics(
            latency_ms=round(retrieval_latency_ms + gen_res.timing.latency_ms, 2),
            ttft_ms=gen_res.timing.ttft_ms,
        ),
    )
