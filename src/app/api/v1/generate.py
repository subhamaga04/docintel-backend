import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import StreamingResponse

from app.api.deps import (
    LLMClientDep,
    OptionalDBSessionDep,
    ResponseCacheDep,
    enforce_rate_limit,
    get_app_settings,
)
from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.logging import request_id_ctx
from app.schemas.generation import (
    GenerateRequest,
    GenerateResponse,
    StreamErrorEvent,
)
from app.services.cache import build_cache_key
from app.services.telemetry import record_request_log

logger = logging.getLogger("app.api.generate")
router = APIRouter(tags=["generation"])


def _format_sse(event: str, payload_json: str) -> str:
    return f"event: {event}\ndata: {payload_json}\n\n"


@router.post(
    "/generate",
    response_model=GenerateResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_rate_limit)],
)
async def generate_text(
    payload: GenerateRequest,
    response: Response,
    llm_client: LLMClientDep,
    settings: Annotated[Settings, Depends(get_app_settings)],
    db_session: OptionalDBSessionDep,
    cache: ResponseCacheDep,
) -> GenerateResponse:
    started = time.perf_counter()
    cacheable = payload.temperature == 0.0 and cache.is_active
    cache_key: str | None = None

    if cacheable:
        cache_key = build_cache_key(
            endpoint="/api/v1/generate",
            model=settings.gemini_model,
            payload=payload.model_dump(mode="json"),
        )
        cached = await cache.get_json(cache_key)
        if cached is not None:
            hit_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            hit_response = GenerateResponse.model_validate(
                {
                    **cached,
                    "request_id": request_id_ctx.get(),
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0,
                    },
                    "timing": {
                        "latency_ms": hit_latency_ms,
                        "ttft_ms": None,
                    },
                }
            )
            response.headers["X-Cache"] = "HIT"
            await record_request_log(
                db_session,
                request_id=hit_response.request_id,
                endpoint="/api/v1/generate",
                model=hit_response.model,
                status_code=status.HTTP_200_OK,
                attempts=0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=hit_latency_ms,
            )
            return hit_response

    result = await llm_client.generate(payload)

    if cacheable and cache_key is not None:
        await cache.set_json(cache_key, result.model_dump(mode="json"))
        response.headers["X-Cache"] = "MISS"
    else:
        response.headers["X-Cache"] = "BYPASS"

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


@router.post(
    "/generate/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_rate_limit)],
)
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
