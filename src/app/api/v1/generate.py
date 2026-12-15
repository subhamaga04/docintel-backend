import asyncio
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request, status
from fastapi.responses import StreamingResponse

from app.api.deps import LLMClientDep, OptionalDBSessionDep
from app.core.exceptions import AppError
from app.core.logging import request_id_ctx
from app.schemas.generation import (
    GenerateRequest,
    GenerateResponse,
    StreamErrorEvent,
)
from app.services.telemetry import record_request_log

logger = logging.getLogger("app.api.generate")
router = APIRouter(tags=["generation"])


def _format_sse(event: str, payload_json: str) -> str:
    return f"event: {event}\ndata: {payload_json}\n\n"


@router.post(
    "/generate",
    response_model=GenerateResponse,
    status_code=status.HTTP_200_OK,
)
async def generate_text(
    payload: GenerateRequest,
    llm_client: LLMClientDep,
    db_session: OptionalDBSessionDep,
) -> GenerateResponse:
    result = await llm_client.generate(payload)
    await record_request_log(
        db_session,
        request_id=result.request_id,
        endpoint="/api/v1/generate",
        model=result.model,
        status_code=status.HTTP_200_OK,
        attempts=1,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        total_tokens=result.usage.total_tokens,
        estimated_cost_usd=result.usage.estimated_cost_usd,
        latency_ms=result.timing.latency_ms,
    )
    return result


@router.post("/generate/stream", status_code=status.HTTP_200_OK)
async def generate_text_stream(
    payload: GenerateRequest,
    request: Request,
    llm_client: LLMClientDep,
) -> StreamingResponse:
    """SSE token streaming with TTFT telemetry, proxy anti-buffering, and disconnect handling."""

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in llm_client.stream_generate(payload):
                if await request.is_disconnected():
                    logger.info("llm_stream_client_disconnected")
                    return
                yield _format_sse(event.type, event.model_dump_json())
        except asyncio.CancelledError:
            logger.info("llm_stream_cancelled")
            raise
        except AppError as exc:
            error_event = StreamErrorEvent(
                code=exc.code,
                message=exc.message,
                request_id=request_id_ctx.get(),
            )
            yield _format_sse("error", error_event.model_dump_json())
        except Exception:
            logger.exception("llm_stream_unexpected_error")
            error_event = StreamErrorEvent(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected error occurred during streaming.",
                request_id=request_id_ctx.get(),
            )
            yield _format_sse("error", error_event.model_dump_json())

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
