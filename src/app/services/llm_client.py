import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.config import Settings
from app.core.exceptions import (
    UpstreamLLMError,
    UpstreamRateLimitError,
    UpstreamTimeoutError,
)
from app.core.logging import request_id_ctx
from app.schemas.common import TimingMetrics, UsageMetrics
from app.schemas.generation import (
    GenerateRequest,
    GenerateResponse,
    StreamDoneEvent,
    StreamTokenEvent,
)

logger = logging.getLogger("app.llm_client")

# Estimated USD cost per 1M tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}
DEFAULT_PRICING_USD_PER_1M: tuple[float, float] = (0.15, 0.60)


class GeminiClient:
    """Thin async REST client for Gemini using a shared httpx connection pool."""

    def __init__(self, http_client: httpx.AsyncClient, settings: Settings) -> None:
        self._http_client = http_client
        self._settings = settings

    def _build_payload(self, req: GenerateRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
            "generationConfig": {
                "temperature": req.temperature,
                "maxOutputTokens": req.max_tokens,
            },
        }
        if req.system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": req.system_instruction}]
            }
        return payload

    def _auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._settings.gemini_api_key.get_secret_value()}

    def _estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(
            self._settings.gemini_model, DEFAULT_PRICING_USD_PER_1M
        )
        cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000
        return round(cost, 8)

    def _parse_usage(self, data: dict[str, Any]) -> UsageMetrics:
        meta = data.get("usageMetadata") or {}
        prompt_tokens = int(meta.get("promptTokenCount", 0))
        completion_tokens = int(meta.get("candidatesTokenCount", 0))
        total_tokens = int(
            meta.get("totalTokenCount", prompt_tokens + completion_tokens)
        )
        return UsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=self._estimate_cost_usd(prompt_tokens, completion_tokens),
        )

    @staticmethod
    def _extract_text_optional(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(
            part.get("text", "") for part in parts if isinstance(part, dict)
        )

    @classmethod
    def _extract_text(cls, data: dict[str, Any]) -> str:
        text = cls._extract_text_optional(data)
        if not text:
            raise UpstreamLLMError("Upstream LLM returned an empty response.")
        return text

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.status_code < 400:
            return

        logger.warning(
            "llm_upstream_rejected",
            extra={
                "extra_fields": {
                    "upstream_status": response.status_code,
                    "upstream_url": str(response.request.url),
                    "upstream_body": response.text[:300],
                }
            },
        )
        if response.status_code == 429:
            raise UpstreamRateLimitError()
        if response.status_code >= 500:
            raise UpstreamLLMError(
                message="Upstream LLM service is temporarily unavailable.",
                status_code=502,
            )
        raise UpstreamLLMError(
            message=f"Upstream LLM rejected the request (HTTP {response.status_code}).",
            status_code=502,
        )

    async def generate(self, req: GenerateRequest) -> GenerateResponse:
        model = self._settings.gemini_model
        url = f"models/{model}:generateContent"
        start = time.perf_counter()

        try:
            response = await self._http_client.post(
                url,
                headers=self._auth_headers(),
                json=self._build_payload(req),
            )
        except httpx.TimeoutException as exc:
            logger.warning(
                "llm_timeout",
                extra={"extra_fields": {"timeout_type": type(exc).__name__, "model": model}},
            )
            raise UpstreamTimeoutError() from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "llm_http_error",
                extra={"extra_fields": {"error_type": type(exc).__name__, "detail": str(exc)}},
            )
            raise UpstreamLLMError("Network error while contacting upstream LLM.") from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self._raise_for_status(response)

        data = response.json()
        text = self._extract_text(data)
        usage = self._parse_usage(data)

        logger.info(
            "llm_generate_completed",
            extra={
                "extra_fields": {
                    "model": model,
                    "prompt_chars": len(req.prompt),
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "estimated_cost_usd": usage.estimated_cost_usd,
                    "latency_ms": latency_ms,
                }
            },
        )

        return GenerateResponse(
            request_id=request_id_ctx.get(),
            model=model,
            text=text,
            usage=usage,
            timing=TimingMetrics(latency_ms=latency_ms),
        )

    async def stream_generate(
        self, req: GenerateRequest
    ) -> AsyncIterator[StreamTokenEvent | StreamDoneEvent]:
        """Streams token deltas from Gemini SSE and finishes with a typed done event."""
        model = self._settings.gemini_model
        url = f"models/{model}:streamGenerateContent"
        start = time.perf_counter()
        ttft_ms: float | None = None
        usage = UsageMetrics()

        try:
            async with self._http_client.stream(
                "POST",
                url,
                params={"alt": "sse"},
                headers=self._auth_headers(),
                json=self._build_payload(req),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._raise_for_status(response)

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue

                    raw_json = line.removeprefix("data:").strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue

                    try:
                        chunk = json.loads(raw_json)
                    except json.JSONDecodeError:
                        logger.warning("llm_stream_malformed_chunk")
                        continue

                    if "usageMetadata" in chunk:
                        usage = self._parse_usage(chunk)

                    delta = self._extract_text_optional(chunk)
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                        yield StreamTokenEvent(delta=delta)
        except httpx.TimeoutException as exc:
            logger.warning(
                "llm_stream_timeout",
                extra={"extra_fields": {"timeout_type": type(exc).__name__, "model": model}},
            )
            raise UpstreamTimeoutError() from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "llm_stream_http_error",
                extra={"extra_fields": {"error_type": type(exc).__name__, "detail": str(exc)}},
            )
            raise UpstreamLLMError("Network error while streaming from upstream LLM.") from exc

        total_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "llm_stream_completed",
            extra={
                "extra_fields": {
                    "model": model,
                    "prompt_chars": len(req.prompt),
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "estimated_cost_usd": usage.estimated_cost_usd,
                    "ttft_ms": ttft_ms,
                    "latency_ms": total_ms,
                }
            },
        )

        yield StreamDoneEvent(
            request_id=request_id_ctx.get(),
            model=model,
            usage=usage,
            timing=TimingMetrics(latency_ms=total_ms, ttft_ms=ttft_ms),
        )