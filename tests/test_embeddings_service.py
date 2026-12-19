import json
import math

import httpx
import pytest

from app.services.embeddings import EmbeddingError, GeminiEmbeddingClient, l2_normalize


def test_l2_normalize_produces_unit_norm_and_rejects_zero_vector() -> None:
    vec = l2_normalize([3.0, 4.0])
    assert math.isclose(vec[0], 0.6, rel_tol=1e-9)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-9)
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-9)

    with pytest.raises(ValueError, match="zero vector"):
        l2_normalize([0.0, 0.0, 0.0])


async def test_embed_documents_splits_batches_and_normalizes() -> None:
    captured_batches: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        assert request.url.path == "/v1beta/models/gemini-embedding-001:batchEmbedContents"
        body = json.loads(request.content.decode("utf-8"))
        reqs = body["requests"]
        captured_batches.append(reqs)
        return httpx.Response(
            200,
            json={"embeddings": [{"values": [3.0, 4.0, 0.0, 0.0]} for _ in reqs]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            http_client=http_client,
            api_key="test-key",
            output_dimensionality=4,
            max_batch_size=2,
            retry_min_wait_s=0.0,
            retry_max_wait_s=0.0,
        )
        vectors = await client.embed_documents(
            ["chunk 0", "chunk 1", "chunk 2", "chunk 3", "chunk 4"],
            title="Architecture Doc",
        )

    assert len(captured_batches) == 3
    assert [len(b) for b in captured_batches] == [2, 2, 1]
    assert captured_batches[0][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert captured_batches[0][0]["title"] == "Architecture Doc"
    assert captured_batches[0][0]["outputDimensionality"] == 4
    assert len(vectors) == 5
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9) for v in vectors)


async def test_embed_query_uses_retrieval_query_task_type_without_title() -> None:
    captured_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"embeddings": [{"values": [0.0, 5.0, 0.0, 0.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            http_client=http_client,
            api_key="test-key",
            output_dimensionality=4,
            retry_min_wait_s=0.0,
            retry_max_wait_s=0.0,
        )
        vector = await client.embed_query("how does pgvector hnsw work?")

    req_item = captured_body["requests"][0]
    assert req_item["taskType"] == "RETRIEVAL_QUERY"
    assert "title" not in req_item
    assert vector == [0.0, 1.0, 0.0, 0.0]


async def test_embed_retries_transient_503_and_recovers() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0, 0.0, 0.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            http_client=http_client,
            api_key="test-key",
            output_dimensionality=4,
            max_attempts=3,
            retry_min_wait_s=0.0,
            retry_max_wait_s=0.0,
        )
        vectors = await client.embed_documents(["retry me"])

    assert attempts == 3
    assert vectors == [[1.0, 0.0, 0.0, 0.0]]


async def test_embed_fails_fast_on_400_without_retrying() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            http_client=http_client,
            api_key="test-key",
            output_dimensionality=4,
            max_attempts=3,
            retry_min_wait_s=0.0,
            retry_max_wait_s=0.0,
        )
        with pytest.raises(EmbeddingError) as exc_info:
            await client.embed_documents(["bad payload"])

    assert attempts == 1
    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is False


async def test_embed_rejects_dimension_mismatch() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            http_client=http_client,
            api_key="test-key",
            output_dimensionality=4,
            retry_min_wait_s=0.0,
            retry_max_wait_s=0.0,
        )
        with pytest.raises(EmbeddingError) as exc_info:
            await client.embed_documents(["wrong dim"])

    assert exc_info.value.code == "EMBEDDING_DIMENSION_MISMATCH"
    assert exc_info.value.status_code == 502
