import logging
import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.core.exceptions import AppError

logger = logging.getLogger("app.embeddings")

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIM = 768
MAX_BATCH_SIZE = 100


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


class EmbeddingError(AppError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "EMBEDDING_UPSTREAM_ERROR",
        status_code: int = 502,
        retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            code=code,
            status_code=status_code,
            retryable=retryable,
        )


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalizes a vector so Matryoshka-truncated dimensions preserve unit cosine norm."""
    if not vector:
        raise ValueError("Cannot L2-normalize an empty vector.")

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        raise ValueError("Cannot L2-normalize a zero vector.")

    return [float(v) / norm for v in vector]


def _is_retryable_embedding_error(exc: BaseException) -> bool:
    return isinstance(exc, EmbeddingError) and exc.retryable


class GeminiEmbeddingClient:
    """Async pooled Gemini embedding client with sub-batching, retries, and L2 normalization."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        output_dimensionality: int = DEFAULT_EMBEDDING_DIM,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        max_batch_size: int = MAX_BATCH_SIZE,
        max_attempts: int = 3,
        retry_min_wait_s: float = 0.5,
        retry_max_wait_s: float = 8.0,
    ) -> None:
        if max_batch_size < 1 or max_batch_size > MAX_BATCH_SIZE:
            raise ValueError(f"max_batch_size must be between 1 and {MAX_BATCH_SIZE}.")
        if output_dimensionality < 1:
            raise ValueError("output_dimensionality must be positive.")

        self._http_client = http_client
        self._api_key = api_key
        self._model = model
        self._output_dimensionality = output_dimensionality
        self._base_url = base_url.rstrip("/")
        self._max_batch_size = max_batch_size
        self._max_attempts = max(1, max_attempts)
        self._retry_min_wait_s = max(0.0, retry_min_wait_s)
        self._retry_max_wait_s = max(self._retry_min_wait_s, retry_max_wait_s)

    @property
    def model(self) -> str:
        return self._model

    @property
    def output_dimensionality(self) -> int:
        return self._output_dimensionality

    async def embed_documents(
        self,
        texts: Sequence[str],
        *,
        title: str | None = None,
    ) -> list[list[float]]:
        """Embeds document chunks in sub-batches optimized for corpus indexing."""
        return await self._embed_many(
            texts,
            task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT,
            title=title,
        )

    async def embed_query(self, query: str) -> list[float]:
        """Embeds a single search query optimized for asymmetric retrieval."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingError(
                "Query text must not be blank.",
                code="INVALID_EMBEDDING_INPUT",
                status_code=400,
                retryable=False,
            )
        vectors = await self._embed_many(
            [cleaned],
            task_type=EmbeddingTaskType.RETRIEVAL_QUERY,
            title=None,
        )
        return vectors[0]

    async def _embed_many(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType,
        title: str | None,
    ) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self._max_batch_size):
            batch = texts[start : start + self._max_batch_size]
            batch_vectors = await self._embed_batch_with_retries(
                batch,
                task_type=task_type,
                title=title,
            )
            all_vectors.extend(batch_vectors)

        return all_vectors

    async def _embed_batch_with_retries(
        self,
        batch: Sequence[str],
        *,
        task_type: EmbeddingTaskType,
        title: str | None,
    ) -> list[list[float]]:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(
                multiplier=self._retry_min_wait_s,
                max=self._retry_max_wait_s,
            ),
            retry=retry_if_exception(_is_retryable_embedding_error),
            reraise=True,
        )

        async for attempt in retrying:
            with attempt:
                attempt_num = attempt.retry_state.attempt_number
                try:
                    return await self._send_batch_request(
                        batch,
                        task_type=task_type,
                        title=title,
                    )
                except EmbeddingError as exc:
                    if exc.retryable and attempt_num < self._max_attempts:
                        logger.warning(
                            "embedding_batch_retrying",
                            extra={
                                "attempt": attempt_num,
                                "max_attempts": self._max_attempts,
                                "batch_size": len(batch),
                                "error_code": exc.code,
                            },
                        )
                    raise

        raise EmbeddingError("Embedding retry loop terminated unexpectedly.")

    async def _send_batch_request(
        self,
        batch: Sequence[str],
        *,
        task_type: EmbeddingTaskType,
        title: str | None,
    ) -> list[list[float]]:
        if self._base_url.endswith("/v1beta"):
            url = f"{self._base_url}/models/{self._model}:batchEmbedContents"
        else:
            url = f"{self._base_url}/v1beta/models/{self._model}:batchEmbedContents"
        requests_payload: list[dict[str, Any]] = []

        for text in batch:
            item: dict[str, Any] = {
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type.value,
                "outputDimensionality": self._output_dimensionality,
            }
            if title and task_type == EmbeddingTaskType.RETRIEVAL_DOCUMENT:
                item["title"] = title
            requests_payload.append(item)

        try:
            response = await self._http_client.post(
                url,
                headers={
                    "x-goog-api-key": self._api_key,
                    "Content-Type": "application/json",
                },
                json={"requests": requests_payload},
            )
        except httpx.TimeoutException as exc:
            raise EmbeddingError(
                "Upstream embedding request timed out.",
                code="EMBEDDING_TIMEOUT",
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                "Upstream embedding network error.",
                code="EMBEDDING_NETWORK_ERROR",
                status_code=502,
                retryable=True,
            ) from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise EmbeddingError(
                f"Upstream embedding service returned transient HTTP {response.status_code}.",
                code="EMBEDDING_UPSTREAM_TRANSIENT",
                status_code=503 if response.status_code >= 500 else 429,
                retryable=True,
            )

        if response.status_code >= 400:
            raise EmbeddingError(
                f"Upstream embedding request rejected with HTTP {response.status_code}.",
                code="EMBEDDING_UPSTREAM_REJECTED",
                status_code=502,
                retryable=False,
            )

        return self._parse_batch_response(response, expected_count=len(batch))

    def _parse_batch_response(
        self,
        response: httpx.Response,
        *,
        expected_count: int,
    ) -> list[list[float]]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingError(
                "Upstream embedding service returned non-JSON payload.",
                code="EMBEDDING_RESPONSE_INVALID",
                status_code=502,
                retryable=False,
            ) from exc

        embeddings_raw = payload.get("embeddings")
        if not isinstance(embeddings_raw, list) or len(embeddings_raw) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embeddings from upstream, got "
                f"{len(embeddings_raw) if isinstance(embeddings_raw, list) else 'invalid'}.",
                code="EMBEDDING_RESPONSE_INVALID",
                status_code=502,
                retryable=False,
            )

        normalized_vectors: list[list[float]] = []
        for idx, entry in enumerate(embeddings_raw):
            values = entry.get("values") if isinstance(entry, dict) else None
            if not isinstance(values, list) or len(values) != self._output_dimensionality:
                raise EmbeddingError(
                    f"Embedding at index {idx} has invalid dimension "
                    f"(expected {self._output_dimensionality}).",
                    code="EMBEDDING_DIMENSION_MISMATCH",
                    status_code=502,
                    retryable=False,
                )
            try:
                normalized_vectors.append(l2_normalize(values))
            except ValueError as exc:
                raise EmbeddingError(
                    f"Embedding at index {idx} could not be normalized: {exc}",
                    code="EMBEDDING_RESPONSE_INVALID",
                    status_code=502,
                    retryable=False,
                ) from exc

        return normalized_vectors
