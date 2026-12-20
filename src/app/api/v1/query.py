import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse

from app.api.deps import (
    DBSessionDep,
    EmbeddingClientDep,
    LLMClientDep,
    enforce_rate_limit,
    get_app_settings,
)
from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.logging import request_id_ctx
from app.schemas.common import TimingMetrics, UsageMetrics
from app.schemas.generation import (
    GenerateRequest,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamTokenEvent,
)
from app.schemas.query import (
    QueryRequest,
    QueryResponse,
    QueryStreamCitationsEvent,
    QueryStreamDoneEvent,
)
from app.services.rag import (
    ABSTENTION_TEXT,
    RAG_SYSTEM_INSTRUCTION,
    answer_query,
    build_rag_prompt,
    detect_abstention,
    extract_cited_indices,
    retrieve_rag_context,
)
from app.services.telemetry import record_request_log

logger = logging.getLogger("app.api.query")
router = APIRouter(prefix="/query", tags=["rag"])

SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def _format_sse(event: str, payload_json: str) -> str:
    return f"event: {event}\ndata: {payload_json}\n\n"


@router.post(
    "",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_rate_limit)],
)
async def query_documents(
    payload: QueryRequest,
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
    llm_client: LLMClientDep,
    settings: SettingsDep,
) -> QueryResponse:
    req_id = request_id_ctx.get()
    result = await answer_query(
        db_session,
        embedding_client=embedding_client,
        llm_client=llm_client,
        model_name=settings.gemini_model,
        request_id=req_id,
        payload=payload,
    )

    await record_request_log(
        db_session,
        request_id=result.request_id,
        endpoint="/api/v1/query",
        model=result.model,
        status_code=status.HTTP_200_OK,
        attempts=0 if not result.citations else 1,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        total_tokens=result.usage.total_tokens,
        estimated_cost_usd=result.usage.estimated_cost_usd,
        latency_ms=result.timing.latency_ms,
    )
    return result


@router.post(
    "/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_rate_limit)],
)
async def query_documents_stream(
    payload: QueryRequest,
    request: Request,
    db_session: DBSessionDep,
    embedding_client: EmbeddingClientDep,
    llm_client: LLMClientDep,
    settings: SettingsDep,
) -> StreamingResponse:
    """Streams citations first, then grounded token deltas, then a typed done event."""
    req_id = request_id_ctx.get()
    context_block, citations, retrieval_latency_ms, degraded = await retrieve_rag_context(
        db_session,
        embedding_client=embedding_client,
        payload=payload,
    )

    async def event_stream() -> AsyncIterator[str]:
        citations_event = QueryStreamCitationsEvent(
            request_id=req_id,
            mode=payload.mode,
            degraded_to_keyword=degraded,
            retrieval_latency_ms=retrieval_latency_ms,
            citations=citations,
        )
        yield _format_sse("citations", citations_event.model_dump_json())

        if not citations:
            yield _format_sse("token", StreamTokenEvent(delta=ABSTENTION_TEXT).model_dump_json())
            done_event = QueryStreamDoneEvent(
                request_id=req_id,
                model=settings.gemini_model,
                abstained=True,
                cited_indices=[],
                retrieval_latency_ms=retrieval_latency_ms,
                usage=UsageMetrics(),
                timing=TimingMetrics(latency_ms=retrieval_latency_ms, ttft_ms=retrieval_latency_ms),
            )
            yield _format_sse("done", done_event.model_dump_json())
            return

        gen_req = GenerateRequest(
            prompt=build_rag_prompt(question=payload.question, context_block=context_block),
            system_instruction=RAG_SYSTEM_INSTRUCTION,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        accumulated: list[str] = []

        try:
            async for event in llm_client.stream_generate(gen_req):
                if await request.is_disconnected():
                    logger.info("rag_stream_client_disconnected")
                    return

                if isinstance(event, StreamTokenEvent):
                    accumulated.append(event.delta)
                    yield _format_sse("token", event.model_dump_json())
                elif isinstance(event, StreamDoneEvent):
                    full_answer = "".join(accumulated)
                    cited_indices = extract_cited_indices(full_answer, max_index=len(citations))
                    done_event = QueryStreamDoneEvent(
                        request_id=req_id,
                        model=event.model,
                        abstained=detect_abstention(full_answer, cited_indices),
                        cited_indices=cited_indices,
                        retrieval_latency_ms=retrieval_latency_ms,
                        usage=event.usage,
                        timing=TimingMetrics(
                            latency_ms=round(retrieval_latency_ms + event.timing.latency_ms, 2),
                            ttft_ms=event.timing.ttft_ms,
                        ),
                    )
                    yield _format_sse("done", done_event.model_dump_json())
        except asyncio.CancelledError:
            logger.info("rag_stream_cancelled")
            raise
        except AppError as exc:
            error_event = StreamErrorEvent(
                code=exc.code,
                message=exc.message,
                request_id=req_id,
            )
            yield _format_sse("error", error_event.model_dump_json())
        except Exception:
            logger.exception("rag_stream_unexpected_error")
            error_event = StreamErrorEvent(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected error occurred during grounded streaming.",
                request_id=req_id,
            )
            yield _format_sse("error", error_event.model_dump_json())

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
