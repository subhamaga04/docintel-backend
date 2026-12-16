import time
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import (
    LLMClientDep,
    OptionalDBSessionDep,
    ResponseCacheDep,
    enforce_rate_limit,
    get_app_settings,
)
from app.core.config import Settings
from app.core.logging import request_id_ctx
from app.schemas.extraction import (
    DocumentExtraction,
    ExtractRequest,
    ExtractResponse,
)
from app.services.cache import build_cache_key
from app.services.telemetry import record_request_log

router = APIRouter(tags=["extraction"])

EXTRACTION_SYSTEM_INSTRUCTION = (
    "You are a precision document extraction engine. "
    "Extract ONLY facts, entities, and action items explicitly supported by the input text. "
    "Never invent owners, metrics, or tasks; return an empty list when none are present."
)


def _build_extraction_prompt(payload: ExtractRequest) -> str:
    if payload.focus:
        return f"Extraction focus: {payload.focus.strip()}\n\nSource document:\n{payload.text}"
    return f"Source document:\n{payload.text}"


@router.post(
    "/extract",
    response_model=ExtractResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(enforce_rate_limit)],
)
async def extract_document(
    payload: ExtractRequest,
    response: Response,
    llm_client: LLMClientDep,
    settings: Annotated[Settings, Depends(get_app_settings)],
    db_session: OptionalDBSessionDep,
    cache: ResponseCacheDep,
) -> ExtractResponse:
    """Extracts strictly validated structured fields from unstructured text."""
    started = time.perf_counter()
    cacheable = payload.temperature == 0.0 and cache.is_active
    cache_key: str | None = None

    if cacheable:
        cache_key = build_cache_key(
            endpoint="/api/v1/extract",
            model=settings.gemini_model,
            payload=payload.model_dump(mode="json"),
        )
        cached = await cache.get_json(cache_key)
        if cached is not None:
            hit_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            hit_response = ExtractResponse.model_validate(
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
                endpoint="/api/v1/extract",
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

    extraction, usage, timing, attempts = await llm_client.generate_structured(
        prompt=_build_extraction_prompt(payload),
        response_schema=DocumentExtraction,
        system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    result = ExtractResponse(
        request_id=request_id_ctx.get(),
        model=settings.gemini_model,
        attempts=attempts,
        extraction=extraction,
        usage=usage,
        timing=timing,
    )

    if cacheable and cache_key is not None:
        await cache.set_json(cache_key, result.model_dump(mode="json"))
        response.headers["X-Cache"] = "MISS"
    else:
        response.headers["X-Cache"] = "BYPASS"

    await record_request_log(
        db_session,
        request_id=result.request_id,
        endpoint="/api/v1/extract",
        model=result.model,
        status_code=status.HTTP_200_OK,
        attempts=result.attempts,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
        latency_ms=timing.latency_ms,
    )
    return result
