from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.deps import LLMClientDep, OptionalDBSessionDep, get_app_settings
from app.core.config import Settings
from app.core.logging import request_id_ctx
from app.schemas.extraction import (
    DocumentExtraction,
    ExtractRequest,
    ExtractResponse,
)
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
)
async def extract_document(
    payload: ExtractRequest,
    llm_client: LLMClientDep,
    settings: Annotated[Settings, Depends(get_app_settings)],
    db_session: OptionalDBSessionDep,
) -> ExtractResponse:
    """Extracts strictly validated structured fields from unstructured text."""
    extraction, usage, timing, attempts = await llm_client.generate_structured(
        prompt=_build_extraction_prompt(payload),
        response_schema=DocumentExtraction,
        system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    response = ExtractResponse(
        request_id=request_id_ctx.get(),
        model=settings.gemini_model,
        attempts=attempts,
        extraction=extraction,
        usage=usage,
        timing=timing,
    )
    await record_request_log(
        db_session,
        request_id=response.request_id,
        endpoint="/api/v1/extract",
        model=response.model,
        status_code=status.HTTP_200_OK,
        attempts=response.attempts,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
        latency_ms=timing.latency_ms,
    )
    return response
